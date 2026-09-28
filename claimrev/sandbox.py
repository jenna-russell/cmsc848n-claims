"""Run analysis scripts in a working directory with no network access."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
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
    extra_env: dict[str, str] = field(default_factory=dict)

    def _env(self, workdir: Path) -> dict[str, str]:
        n = str(self.threads)
        return {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(workdir),
            "MPLBACKEND": "Agg",
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n,
            **self.extra_env,
        }

    def run_script(self, workdir: Path, script: str = "analysis.py") -> ExecResult:
        # A new PID namespace: when the script exits (or is killed on timeout) the kernel kills everything it
        # started, including background jobs an agent detaches with nohup/& (these once exhausted the host's
        # open-file table).
        ns = "-rn" if self.isolate_network else "-r"
        cmd = ["unshare", ns, "--pid", "--fork", "--kill-child", str(self.python), script]
        start = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=workdir, env=self._env(workdir), capture_output=True,
                                  text=True, timeout=self.timeout_s)
            return ExecResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
                              timed_out=False, seconds=time.monotonic() - start)
        except subprocess.TimeoutExpired as e:
            return ExecResult(returncode=-1, stdout=_decode(e.stdout), stderr=_decode(e.stderr),
                              timed_out=True, seconds=time.monotonic() - start)


def _decode(data: bytes | str | None) -> str:
    if data is None:
        return ""
    return data if isinstance(data, str) else data.decode(errors="replace")


def fresh_copy(files: dict[str, Path], dest: Path) -> Path:
    """Create ``dest`` containing exactly ``files`` (name -> source path)."""
    remove_tree(dest)
    dest.mkdir(parents=True)
    for name, src in files.items():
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
