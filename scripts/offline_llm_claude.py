#!/usr/bin/env python3
"""Answer pending offline model requests (claimrev.llm) with the Claude Code CLI.

Usage:  python scripts/offline_llm_claude.py <offline-dir> --model haiku [--claude /path/to/claude] [--workers 4]

For every ``<offline-dir>/requests/<key>.json`` without a response, this runs one tool-free, single-turn
``claude -p`` call and writes ``<offline-dir>/responses/<key>.json``. The CLI must be signed in
(``claude auth login``); it uses that account's plan. Only the standard library is needed, so this can run on a
machine that has the CLI but not the claimrev environment (copy the offline folder there and back).

What the model sees: the request's messages only. Tools are disabled (``--tools ""``), the system prompt is the
one line below, and no project settings, memory or MCP servers are loaded. A multi-message request is sent as a
transcript. The CLI cannot set temperature or a seed; the seed still separates requests because it is part of
the key. If the request has a JSON schema it is passed with ``--json-schema``; code fences around a JSON reply
are removed, and nothing else in the reply is changed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SYSTEM = "You are a careful assistant. Follow the instructions in the message exactly."


def transcript(messages: list[dict]) -> str:
    if len(messages) == 1:
        return messages[0]["content"]
    parts = [f"[{m['role'].upper()}]\n{m['content']}" for m in messages]
    return ("Below is a conversation so far. Write the next ASSISTANT message only.\n\n" + "\n\n".join(parts))


def strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def answer(request: Path, responses: Path, claude: str, model: str, timeout: int) -> str:
    req = json.loads(request.read_text())
    out = responses / request.name
    if out.exists():
        return f"{req['key']} exists"
    cmd = [claude, "-p", transcript(req["messages"]), "--model", model, "--output-format", "json", "--tools", "",
           "--system-prompt", SYSTEM, "--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"]
    if req.get("json_schema"):
        cmd += ["--json-schema", json.dumps(req["json_schema"])]
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    with tempfile.TemporaryDirectory() as cwd:  # an empty directory: no project instructions to pick up
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env,
                              stdin=subprocess.DEVNULL)
    try:
        res = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return f"{req['key']} FAILED unparseable CLI output (rc={proc.returncode}): {proc.stderr[-300:]}"
    if res.get("is_error") or proc.returncode != 0:
        return f"{req['key']} FAILED {str(res.get('result'))[:300]}"
    structured = res.get("structured_output")
    content = json.dumps(structured) if structured is not None else res.get("result", "")
    if req.get("json_schema") and structured is None:
        content = strip_fences(content)
    u = res.get("usage", {})
    models = sorted((res.get("modelUsage") or {}).keys())
    out.write_text(json.dumps({
        "content": content,
        "input_tokens": u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
        + u.get("cache_read_input_tokens", 0),
        "output_tokens": u.get("output_tokens", 0),
        "model": ", ".join(models) or model, "answered_by": "claude -p", "cli_system_prompt": SYSTEM,
    }, indent=2, ensure_ascii=False))
    return f"{req['key']} ok ({u.get('output_tokens', 0)} output tokens)"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("offline_dir", type=Path)
    p.add_argument("--model", required=True, help="CLI model name or alias, e.g. haiku or sonnet")
    p.add_argument("--claude", default="claude", help="path to the Claude Code CLI")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=int, default=900)
    args = p.parse_args()
    responses = args.offline_dir / "responses"
    responses.mkdir(parents=True, exist_ok=True)
    pending = [r for r in sorted((args.offline_dir / "requests").glob("*.json")) if not (responses / r.name).exists()]
    print(f"{len(pending)} pending request(s)")
    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        for line in pool.map(lambda r: answer(r, responses, args.claude, args.model, args.timeout), pending):
            print(line)


if __name__ == "__main__":
    main()
