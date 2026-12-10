"""Chat clients for single-call methods: a served OpenAI-compatible endpoint, or an offline request/response folder.

An endpoint spec is ``<model>@<url>``. If ``<url>`` is ``offline:<dir>``, no server is contacted. Each model call
is looked up in ``<dir>/responses/<key>.json``; if the response is not there yet, the request is written to
``<dir>/requests/<key>.json`` and :class:`PendingLLM` is raised, so the revision writes no record and is picked up
again by ``--skip-existing`` once the response exists. This lets a model that is only reachable from another
machine or through another tool (for example the Claude Code CLI, see ``scripts/offline_llm_claude.py``) serve the
single-call methods: run ``claimrev revise``, answer the pending requests, and run it again until nothing is pending
(a method with two sequential calls needs two rounds).

The key is a hash of the model name, the messages, the seed and the output schema, so the same call always maps to
the same file and a different seed is a different request. Sampling parameters are recorded in the request but are
only honoured if whatever answers it can set them.

Response file: ``{"content": str, "input_tokens": int | null, "output_tokens": int | null, "model": str}``.
Token counts are null when the answering tool does not report them; they are then counted as zero.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import OpenAI

OFFLINE = "offline:"


class PendingLLM(Exception):
    """An offline model call has no response yet (deliberately not a RuntimeError: methods must not record it as a
    failed revision)."""


def client_for(url: str) -> Any:
    """An object with ``chat.completions.create(...)``: the OpenAI client, or the offline folder client."""
    if url.startswith(OFFLINE):
        return _OfflineClient(Path(url[len(OFFLINE):]))
    return OpenAI(base_url=url, api_key="local", timeout=1800)


def request_key(model: str, messages: list[dict], seed: int | None, response_format: dict | None) -> str:
    payload = json.dumps({"model": model, "messages": messages, "seed": seed, "response_format": response_format},
                         sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


class _OfflineClient:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, model: str, messages: list[dict], seed: int | None = None,
                response_format: dict | None = None, **params: Any) -> Any:
        key = request_key(model, messages, seed, response_format)
        response = self.root / "responses" / f"{key}.json"
        if not response.exists():
            request = self.root / "requests" / f"{key}.json"
            request.parent.mkdir(parents=True, exist_ok=True)
            schema = (response_format or {}).get("json_schema", {}).get("schema")
            request.write_text(json.dumps({
                "key": key, "model": model, "messages": messages, "seed": seed, "json_schema": schema,
                "params": {k: v for k, v in params.items() if k in ("temperature", "max_tokens")}},
                indent=2, ensure_ascii=False))
            raise PendingLLM(f"offline request {key} has no response yet ({request})")
        data = json.loads(response.read_text())
        usage = SimpleNamespace(prompt_tokens=data.get("input_tokens") or 0,
                                completion_tokens=data.get("output_tokens") or 0)
        message = SimpleNamespace(content=data["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage, model=data.get("model", model))
