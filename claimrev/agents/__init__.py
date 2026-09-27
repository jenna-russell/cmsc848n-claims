"""Agent registry: build an agent from a short spec string.

Specs:
  react:<served-model>@<base_url>   local ReAct loop, e.g. react:qwen3.8-27b@http://localhost:8000/v1
  claude:<model>                    Claude Code CLI, e.g. claude:sonnet
  codex:<model>[:<effort>]          Codex CLI, e.g. codex:gpt-6-luna:high
  codex-local:<served-model>@<url>  Codex CLI against a local vLLM server
"""

from __future__ import annotations

from pathlib import Path

from claimrev.agents.base import Agent, AgentResult, Usage
from claimrev.agents.cli_agents import ClaudeCodeAgent, CodexAgent
from claimrev.agents.react import ReActAgent

__all__ = ["Agent", "AgentResult", "Usage", "make_agent"]


def make_agent(spec: str, transcript_path: Path | None = None, seed: int = 0) -> Agent:
    kind, _, rest = spec.partition(":")
    if kind == "react":
        model, _, url = rest.partition("@")
        return ReActAgent(name=spec, model=model, base_url=url, seed=seed, transcript_path=transcript_path)
    if kind == "claude":
        return ClaudeCodeAgent(name=spec, model=rest, transcript_path=transcript_path)
    if kind == "codex":
        model, _, effort = rest.partition(":")
        return CodexAgent(name=spec, model=model, reasoning_effort=effort or "medium",
                          transcript_path=transcript_path)
    if kind == "codex-local":
        model, _, url = rest.partition("@")
        return CodexAgent(name=spec, model=model, local_base_url=url, transcript_path=transcript_path)
    raise ValueError(f"unknown agent spec: {spec}")
