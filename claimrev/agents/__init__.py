"""Agent registry: build an agent from a short spec string.

Specs:
  react:<served-model>@<base_url>[?opts]  local ReAct loop, e.g. react:qwen3.8-27b@http://localhost:8000/v1?effort=low
  claude:<model>                    Claude Code CLI, e.g. claude:sonnet
  codex:<model>[:<effort>]          Codex CLI, e.g. codex:gpt-6-luna:high
  codex-local:<served-model>@<url>  Codex CLI against a local vLLM server
"""

from __future__ import annotations

from pathlib import Path

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl

from claimrev.agents.base import Agent, AgentResult, Usage
from claimrev.agents.cli_agents import ClaudeCodeAgent, CodexAgent
from claimrev.agents.react import SAMPLING, ReActAgent

__all__ = ["Agent", "AgentResult", "Endpoint", "Usage", "make_agent", "parse_endpoint"]


@dataclass(frozen=True)
class Endpoint:
    """A served model plus per-request reasoning controls, parsed from ``<model>@<url>[?opts]``.

    Options: ``thinking=on|off`` (enable_thinking), ``effort=<level>`` (reasoning_effort),
    ``budget=<int>`` (vLLM thinking_token_budget, a hard cap on reasoning tokens per call).
    """

    model: str
    url: str
    extra_body: dict[str, Any] = field(default_factory=dict)


def parse_endpoint(spec: str) -> Endpoint:
    model, _, rest = spec.partition("@")
    url, _, query = rest.partition("?")
    opts = dict(parse_qsl(query))
    template_kwargs: dict[str, Any] = {}
    extra: dict[str, Any] = dict(SAMPLING)
    if "thinking" in opts:
        template_kwargs["enable_thinking"] = opts.pop("thinking") == "on"
    if "effort" in opts:
        template_kwargs["reasoning_effort"] = extra["reasoning_effort"] = opts.pop("effort")
    if "budget" in opts:
        extra["thinking_token_budget"] = int(opts.pop("budget"))
    if opts:
        raise ValueError(f"unknown endpoint options: {sorted(opts)}")
    if template_kwargs:
        extra["chat_template_kwargs"] = template_kwargs
    return Endpoint(model=model, url=url, extra_body=extra)


def make_agent(spec: str, transcript_path: Path | None = None, seed: int = 0) -> Agent:
    kind, _, rest = spec.partition(":")
    if kind == "react":
        ep = parse_endpoint(rest)
        return ReActAgent(name=spec, model=ep.model, base_url=ep.url, seed=seed, transcript_path=transcript_path,
                          extra_body=ep.extra_body)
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
