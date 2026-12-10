"""The offline request/response client used when a model is not reachable as a server."""

import json

import pytest

from claimrev.llm import PendingLLM, client_for, request_key


def test_offline_call_is_pending_then_answered(tmp_path):
    client = client_for(f"offline:{tmp_path}")
    messages = [{"role": "user", "content": "Revise the report."}]
    schema = {"type": "json_schema", "json_schema": {"name": "r", "schema": {"type": "object"}}}

    with pytest.raises(PendingLLM):
        client.chat.completions.create(model="m", messages=messages, seed=0, temperature=1.0, max_tokens=10,
                                       extra_body={"top_k": 20}, response_format=schema)
    key = request_key("m", messages, 0, schema)
    request = json.loads((tmp_path / "requests" / f"{key}.json").read_text())
    assert request["messages"] == messages and request["json_schema"] == {"type": "object"}
    assert request["params"] == {"temperature": 1.0, "max_tokens": 10}

    (tmp_path / "responses").mkdir()
    (tmp_path / "responses" / f"{key}.json").write_text(json.dumps(
        {"content": '{"revisions": []}', "input_tokens": 12, "output_tokens": None, "model": "m-1"}))
    resp = client.chat.completions.create(model="m", messages=messages, seed=0, response_format=schema)
    assert resp.choices[0].message.content == '{"revisions": []}'
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens) == (12, 0)


def test_key_depends_on_seed_and_messages():
    base = request_key("m", [{"role": "user", "content": "a"}], 0, None)
    assert base == request_key("m", [{"role": "user", "content": "a"}], 0, None)
    assert base != request_key("m", [{"role": "user", "content": "a"}], 1, None)
    assert base != request_key("m", [{"role": "user", "content": "b"}], 0, None)


def test_pending_is_not_a_runtime_error():
    # retrieve-v2 records RuntimeError as a failed revision; a pending call must not become one
    assert not issubclass(PendingLLM, RuntimeError)
