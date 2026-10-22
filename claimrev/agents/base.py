"""Agent interface shared by the local ReAct loop and the CLI agents."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from pydantic import BaseModel


class Usage(BaseModel):
    """Token accounting. ``input_tokens`` is the total prompt size, including ``cached_input_tokens``."""

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    turns: int = 0
    tool_calls: int = 0
    seconds: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        cost = None if self.cost_usd is None and other.cost_usd is None else (self.cost_usd or 0) + (other.cost_usd or 0)
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=cost,
            turns=self.turns + other.turns,
            tool_calls=self.tool_calls + other.tool_calls,
            seconds=self.seconds + other.seconds,
        )


class AgentResult(BaseModel):
    agent: str
    ok: bool
    final_message: str
    usage: Usage
    error: str | None = None


class Agent(Protocol):
    """Works inside ``workdir`` until the instructions are done, then returns."""

    name: str

    def run(self, instructions: str, workdir: Path, required_files: tuple[str, ...] = ()) -> AgentResult:
        """``required_files`` must exist before the agent may finish (enforced where the scaffold allows)."""
        ...
