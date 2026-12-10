"""Frontier coding agents driven through their CLIs (subscription plans).

Both run inside the task's working directory with the same instructions as the
local ReAct agent. Neither CLI can be network-isolated (it talks to its API),
so the analysis they produce is re-executed in the isolated sandbox afterwards.
Codex can also be pointed at a local vLLM server, which gives a second scaffold
over the same local model.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from claimrev.agents.base import AgentResult, Usage


CLAUDE_BASH = tuple(f"Bash({c}:*)" for c in ("python", "python3", "ls", "cd", "cat", "head", "wc", "mkdir", "diff"))
"""Shell commands the Claude Code agent may run without a prompt (there is nobody to answer one)."""
CLAUDE_ENVIRONMENT = ("Environment: nobody can approve a tool call, so a blocked command fails. Work inside the current "
                      "directory. Create files with the Write tool, and run them as `python <file>` in a command of "
                      "its own, without pipes, redirects, heredocs or `python -c`.")
"""Describes the tool limits only; it says nothing about the task."""


@dataclass
class ClaudeCodeAgent:
    name: str
    model: str = "sonnet"
    max_turns: int = 60
    max_budget_usd: float | None = None
    timeout_s: int = 3600
    transcript_path: Path | None = None

    def run(self, instructions: str, workdir: Path, required_files: tuple[str, ...] = ()) -> AgentResult:
        cmd = ["claude", "-p", instructions, "--output-format", "json", "--model", self.model,
               "--max-turns", str(self.max_turns), "--no-session-persistence",
               "--permission-mode", "acceptEdits",
               "--allowedTools", "Read", "Write", "Edit", "Glob", "Grep", *CLAUDE_BASH,
               "--append-system-prompt", CLAUDE_ENVIRONMENT]
        if self.max_budget_usd is not None:
            cmd += ["--max-budget-usd", str(self.max_budget_usd)]
        start = time.monotonic()
        proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=self.timeout_s, env=_env())
        seconds = time.monotonic() - start
        _save(self.transcript_path, proc.stdout, proc.stderr)
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return AgentResult(agent=self.name, ok=False, final_message="", usage=Usage(seconds=seconds),
                               error=f"unparseable output (rc={proc.returncode}): {proc.stderr[-2000:]}")
        u = out.get("usage", {})
        cached = u.get("cache_read_input_tokens", 0)
        usage = Usage(input_tokens=u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + cached,
                      cached_input_tokens=cached,
                      output_tokens=u.get("output_tokens", 0), cost_usd=out.get("total_cost_usd"),
                      turns=out.get("num_turns", 0), seconds=seconds)
        ok = not out.get("is_error", False) and proc.returncode == 0
        return AgentResult(agent=self.name, ok=ok, final_message=out.get("result", ""), usage=usage,
                           error=None if ok else f"{out.get('subtype')}: {out.get('result', '')}"[:2000])


@dataclass
class CodexAgent:
    name: str
    model: str
    reasoning_effort: str = "medium"
    local_base_url: str | None = None
    """If set, Codex talks to this OpenAI-compatible server instead of OpenAI."""
    timeout_s: int = 3600
    transcript_path: Path | None = None
    extra_config: dict[str, str] = field(default_factory=dict)

    def _config(self) -> dict[str, str]:
        # Non-interactive: nobody can approve commands, so never ask; the workspace-write sandbox still
        # confines writes to the task directory.
        cfg = {"model_reasoning_effort": f'"{self.reasoning_effort}"', "approval_policy": '"never"',
               **self.extra_config}
        if self.local_base_url:
            cfg |= {"model_provider": '"local"', "model_providers.local.name": '"local vLLM"',
                    "model_providers.local.base_url": f'"{self.local_base_url}"',
                    "model_providers.local.wire_api": '"responses"'}
        return cfg

    def run(self, instructions: str, workdir: Path, required_files: tuple[str, ...] = ()) -> AgentResult:
        cmd = ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
               "-s", "workspace-write", "-C", str(workdir), "-m", self.model]
        for key, value in self._config().items():
            cmd += ["-c", f"{key}={value}"]
        start = time.monotonic()
        proc = subprocess.run([*cmd, instructions], capture_output=True, text=True, timeout=self.timeout_s,
                              env=_env(), stdin=subprocess.DEVNULL)
        seconds = time.monotonic() - start
        _save(self.transcript_path, proc.stdout, proc.stderr)
        usage, final, error = Usage(seconds=seconds), "", None
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "turn.completed":
                u = event.get("usage", {})
                usage = usage + Usage(input_tokens=u.get("input_tokens", 0), output_tokens=u.get("output_tokens", 0),
                                      cached_input_tokens=u.get("cached_input_tokens", 0), turns=1)
            item = event.get("item", {})
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                final = item.get("text", "")
            if event.get("type") == "item.completed" and item.get("type") == "command_execution":
                usage.tool_calls += 1
            if event.get("type") in ("turn.failed", "error"):
                error = json.dumps(event)[:2000]
        ok = proc.returncode == 0 and error is None
        return AgentResult(agent=self.name, ok=ok, final_message=final, usage=usage,
                           error=error or (None if ok else proc.stderr[-2000:]))


def _env() -> dict[str, str]:
    """Put the analysis environment's python (pandas, scipy, ...) first on PATH as python and python3."""
    bin_dir = str(Path(sys.executable).parent)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}", "MPLBACKEND": "Agg"}


def _save(path: Path | None, stdout: str, stderr: str) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(stdout + ("\n--- stderr ---\n" + stderr if stderr else ""))
