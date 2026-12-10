"""Run analysis scripts in a working directory with no network access and bounded resources.

Each script runs in its own PID namespace (everything it starts dies with it, including detached background jobs)
inside a systemd user scope with a task limit (agent code cannot fork hundreds of workers on a many-core host),
with BLAS and joblib/loky pools capped at ``threads``. Unbounded agent code once exhausted the host's open-file
table: orphaned multiprocessing searches, and 32 concurrent re-runs of n_jobs=-1 scripts on 224 cores."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from pydantic import BaseModel


class ExecResult(BaseModel):
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    seconds: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def observation(self, limit: int = 6000) -> str:
        """Truncated view for an agent's context window."""
        text = f"returncode={self.returncode} timed_out={self.timed_out}\n"
        text += f"--- stdout ---\n{_tail(self.stdout, limit // 2)}\n--- stderr ---\n{_tail(self.stderr, limit // 2)}"
        return text


def _tail(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"[... {len(text) - limit} chars truncated ...]\n{text[-limit:]}"


@dataclass(frozen=True)
class Sandbox:
    python: Path = Path(sys.executable)
    timeout_s: int = 300
    isolate_network: bool = True
    threads: int = 4
    max_tasks: int = 256
    """cgroup limit on processes and threads per script."""
    extra_env: dict[str, str] = field(default_factory=dict)

    def _env(self, workdir: Path) -> dict[str, str]:
        n = str(self.threads)
        return {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(workdir),
            "MPLBACKEND": "Agg",
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n, "LOKY_MAX_CPU_COUNT": n,
            "XDG_RUNTIME_DIR": os.environ.get("XDG_RUNTIME_DIR", ""),  # systemd-run --user finds the user bus here
            **self.extra_env,
        }

    def run_script(self, workdir: Path, script: str = "analysis.py") -> ExecResult:
        ns = "-rn" if self.isolate_network else "-r"
        cmd = ["unshare", ns, "--pid", "--fork", "--kill-child", str(self.python), script]
        if os.environ.get("CLAIMREV_NO_SCOPE") != "1":
            _require_user_scopes()
            cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"TasksMax={self.max_tasks}", *cmd]
        # CLAIMREV_NO_SCOPE=1: inside a batch job with no systemd user bus (e.g. a Slurm compute node), where the
        # scheduler's cgroup already bounds the job; the namespaces (network, pid) are still applied.
        start = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=workdir, env=self._env(workdir), capture_output=True,
                                  text=True, timeout=self.timeout_s)
            return ExecResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
                              timed_out=False, seconds=time.monotonic() - start)
        except subprocess.TimeoutExpired as e:
            return ExecResult(returncode=-1, stdout=_decode(e.stdout), stderr=_decode(e.stderr),
                              timed_out=True, seconds=time.monotonic() - start)


@cache
def _require_user_scopes() -> None:
    """Fail loudly, once, if systemd user scopes are unavailable (otherwise every script would just 'fail')."""
    proc = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "true"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"systemd-run --user --scope unavailable (needs XDG_RUNTIME_DIR): {proc.stderr.strip()}")


def _decode(data: bytes | str | None) -> str:
    if data is None:
        return ""
    return data if isinstance(data, str) else data.decode(errors="replace")


def fresh_copy(files: dict[str, Path], dest: Path) -> Path:
    """Create ``dest`` containing exactly ``files`` (relative path -> source path)."""
    remove_tree(dest)
    dest.mkdir(parents=True)
    for name, src in files.items():
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / name)
    return dest


def make_readonly(root: Path) -> None:
    """Make a file, or a directory tree, read-only so agents cannot overwrite their inputs."""
    paths = [root] if root.is_file() else [*root.rglob("*"), root]
    for p in paths:
        p.chmod(0o444 if p.is_file() else 0o555)


def remove_tree(path: Path) -> None:
    """rmtree that also removes read-only inputs."""
    def onexc(func, target, _exc):  # type: ignore[no-untyped-def]
        Path(target).parent.chmod(0o755)
        Path(target).chmod(0o755)
        func(target)
    if path.exists():
        for p in [path, *path.rglob("*")]:
            if p.is_dir():
                p.chmod(0o755)
        shutil.rmtree(path, onexc=onexc)
