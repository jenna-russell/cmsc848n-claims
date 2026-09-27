"""Minimal ReAct agent over an OpenAI-compatible chat API (vLLM for local models).

The tool surface is deliberately small and identical across experiments:
list/read/write files in the working directory and run a Python script in the
network-isolated sandbox.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import re

from openai import APIConnectionError, APITimeoutError, BadRequestError, InternalServerError, OpenAI

from claimrev.agents.base import AgentResult, Usage
from claimrev.sandbox import Sandbox

SYSTEM = """You are a careful data-analysis agent working in a sandboxed directory.
You act only through tools: list_files, read_file, write_file, run_python, finish.
Python scripts run with pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib and seaborn
available, and with no network access. Write scripts to files, run them, read the output, and fix
errors. When every required file exists and is correct, call finish with a short summary."""

SAMPLING = {"top_p": 0.95, "top_k": 20}
"""Qwen3.8's recommended thinking-mode sampling (with temperature 1.0); also fine for gpt-oss."""

TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "list_files", "description": "List files in the working directory.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file from the working directory.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "max_chars": {"type": "integer", "description": "default 8000"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a text file in the working directory.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "run_python", "description": "Run a Python script from the working directory; returns stdout/stderr.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "finish", "description": "End the task.",
        "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}}},
]


class ToolError(Exception):
    pass


class ContextFull(Exception):
    pass


CONTEXT_ERROR = re.compile(r"maximum context length is (?P<ctx>\d+) tokens.*?prompt contains at least (?P<prompt>\d+)", re.S)
MIN_OUTPUT_TOKENS = 2048


@dataclass
class Workspace:
    root: Path
    sandbox: Sandbox

    def _resolve(self, rel: str) -> Path:
        path = (self.root / rel).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ToolError(f"path escapes the working directory: {rel}")
        return path

    def list_files(self) -> str:
        files = sorted(p for p in self.root.rglob("*") if p.is_file())
        return "\n".join(f"{p.relative_to(self.root)}\t{p.stat().st_size} bytes" for p in files) or "(empty)"

    def read_file(self, path: str, max_chars: int = 8000) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise ToolError(f"no such file: {path}")
        text = target.read_text(errors="replace")
        return text if len(text) <= max_chars else text[:max_chars] + f"\n[... {len(text) - max_chars} more chars]"

    def write_file(self, path: str, content: str) -> str:
        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return f"wrote {len(content)} chars to {path}"

    def run_python(self, path: str) -> str:
        if not self._resolve(path).is_file():
            raise ToolError(f"no such file: {path}")
        return self.sandbox.run_script(self.root, path).observation()


@dataclass
class ReActAgent:
    name: str
    model: str
    base_url: str
    sandbox: Sandbox = field(default_factory=Sandbox)
    max_turns: int = 60
    temperature: float = 1.0
    max_tokens: int = 32768
    seed: int = 0
    transcript_path: Path | None = None
    extra_body: dict[str, Any] = field(default_factory=lambda: dict(SAMPLING))

    def run(self, instructions: str, workdir: Path, required_files: tuple[str, ...] = ()) -> AgentResult:
        client = OpenAI(base_url=self.base_url, api_key="local", timeout=1800)
        ws = Workspace(workdir, self.sandbox)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": instructions}]
        usage, start, final = Usage(), time.monotonic(), None
        try:
            for _ in range(self.max_turns):
                resp = self._complete(client, messages)
                usage = usage + _usage(resp)
                msg = resp.choices[0].message
                messages.append(_assistant_message(msg))
                if not msg.tool_calls:
                    messages.append({"role": "user", "content": "Continue using the tools, or call finish."})
                    continue
                for call in msg.tool_calls:
                    usage.tool_calls += 1
                    problems = _output_problems(workdir, required_files)
                    if call.function.name == "finish" and problems:
                        content = "error: cannot finish yet:\n" + "\n".join(problems)
                    elif call.function.name == "finish":
                        final, content = _args(call.function.arguments).get("message", ""), "finished"
                    else:
                        content = _dispatch(ws, call)
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                if final is not None:
                    break
        except (InternalServerError, APIConnectionError, APITimeoutError, ContextFull) as e:
            return AgentResult(agent=self.name, ok=False, final_message="", usage=usage,
                               error=f"{type(e).__name__}: {e}"[:2000])
        finally:
            usage.seconds = time.monotonic() - start
            self._save(messages)
        ok = final is not None
        return AgentResult(agent=self.name, ok=ok, final_message=final or "", usage=usage,
                           error=None if ok else f"no finish within {self.max_turns} turns")

    def _complete(self, client: OpenAI, messages: list[dict[str, Any]], attempts: int = 3) -> Any:
        """One model call. Server errors (e.g. a malformed gpt-oss tool call) are retried with a new seed; when the
        context is nearly full, the output budget shrinks to what fits (ContextFull if too little is left)."""
        max_tokens, server_errors = self.max_tokens, 0
        while True:
            try:
                return client.chat.completions.create(
                    model=self.model, messages=messages, tools=TOOLS, temperature=self.temperature,
                    max_tokens=max_tokens, seed=self.seed + server_errors, extra_body=self.extra_body)
            except BadRequestError as e:
                limits = CONTEXT_ERROR.search(str(e))
                if not limits:
                    raise
                room = int(limits["ctx"]) - int(limits["prompt"]) - 64
                if room < MIN_OUTPUT_TOKENS or room >= max_tokens:
                    raise ContextFull(f"context full: {limits['prompt']} prompt tokens of {limits['ctx']}") from e
                max_tokens = room
            except (InternalServerError, APIConnectionError, APITimeoutError):
                server_errors += 1
                if server_errors >= attempts:
                    raise

    def _save(self, messages: list[dict[str, Any]]) -> None:
        if self.transcript_path:
            self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
            self.transcript_path.write_text("\n".join(json.dumps(m, default=str) for m in messages))


def _output_problems(workdir: Path, required_files: tuple[str, ...]) -> list[str]:
    """Missing required files, and required .json files that do not parse."""
    problems = []
    for name in required_files:
        path = workdir / name
        if not path.is_file():
            problems.append(f"{name} is missing")
        elif name.endswith(".json"):
            try:
                json.loads(path.read_text())
            except json.JSONDecodeError as e:
                problems.append(f"{name} is not valid JSON: {e}")
    return problems


def _usage(resp: Any) -> Usage:
    u = resp.usage
    cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None) or 0
    return Usage(input_tokens=u.prompt_tokens, output_tokens=u.completion_tokens,
                 cached_input_tokens=cached, turns=1)


def _assistant_message(msg: Any) -> dict[str, Any]:
    # Always echo the reasoning field (empty if the model did not reason): some chat templates (K2-Horizon)
    # require it on every assistant turn, and an empty field faithfully records a turn without reasoning.
    extra = msg.model_extra or {}
    out: dict[str, Any] = {"role": "assistant", "content": msg.content or "",
                           "reasoning_content": extra.get("reasoning") or extra.get("reasoning_content") or ""}
    if msg.tool_calls:
        out["tool_calls"] = [{"id": c.id, "type": "function",
                              "function": {"name": c.function.name, "arguments": c.function.arguments}}
                             for c in msg.tool_calls]
    return out


def _args(raw: str) -> dict[str, Any]:
    parsed = json.loads(raw or "{}")
    if not isinstance(parsed, dict):
        raise ToolError("tool arguments must be a JSON object")
    return parsed


def _dispatch(ws: Workspace, call: Any) -> str:
    name = call.function.name
    try:
        args = _args(call.function.arguments)
        if name == "list_files":
            return ws.list_files()
        if name == "read_file":
            return ws.read_file(args["path"], int(args.get("max_chars", 8000)))
        if name == "write_file":
            return ws.write_file(args["path"], args["content"])
        if name == "run_python":
            return ws.run_python(args["path"])
        if name == "finish":
            return "finished"
        return f"error: unknown tool {name}"
    except (ToolError, KeyError, json.JSONDecodeError, OSError) as e:  # OSError: e.g. writing a read-only input
        return f"error: {type(e).__name__}: {e}"
