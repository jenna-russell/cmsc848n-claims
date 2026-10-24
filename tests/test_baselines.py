"""Baseline contracts, using deterministic model/agent doubles (no server or gold)."""
import json
from types import SimpleNamespace

import pytest

from claimrev.agents import AgentResult, Usage
from claimrev.retrieval import retrieve
from claimrev.stages import revise as revision


@pytest.fixture
def ctx(tmp_path):
    old = tmp_path / "old.csv"
    new = tmp_path / "new.csv"
    script = tmp_path / "analysis.py"
    old.write_text("x\n2\n")
    new.write_text("x\n4\n")
    script.write_text("results['mean_x'] = df.x.mean()\n")
    # No .prompt property: methods other than B1 must not load DataSciBench.
    return revision.RevisionContext(
        task=SimpleNamespace(id="task"), intervention_id="fix", title="Report",
        texts={"C1": "Mean x is 2.", "C2": "There is one row."},
        changelog="Corrected x in row 0 from 2 to 4.",
        original_inputs={"nested/data.csv": old}, corrected_inputs={"nested/data.csv": new},
        analysis_py=script, original_results={"mean_x": 2, "n": 1})


def answer(ids=("C1", "C2")):
    return json.dumps({"revisions": [
        {"claim_id": cid, "label": "update" if cid == "C1" else "keep",
         "new_text": "Mean x is 4." if cid == "C1" else "There is one row."}
        for cid in ids]})


def test_no_revision_preserves_every_sentence_and_cost(ctx, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("B0 must not use tools or models")
    monkeypatch.setattr(revision, "make_agent", forbidden)
    monkeypatch.setattr(revision, "OpenAI", forbidden)
    monkeypatch.setattr(revision, "rerun", forbidden)
    out = tmp_path / "out"
    result = revision.revise(ctx, "none", out, seed=7)
    assert result.ok and result.seed == 7 and result.usage == Usage()
    assert {r.claim_id: r.new_text for r in result.revised.revisions} == ctx.texts
    assert all(r.label == "keep" for r in result.revised.revisions)
    assert json.loads((out / "record.json").read_text())["ok"]


def test_no_tools_critiques_then_revises_and_accounts_both_turns(ctx, tmp_path, monkeypatch):
    calls = []
    def complete(spec, messages, seed, max_tokens, structured=True):
        calls.append((messages.copy(), max_tokens, structured, seed))
        return ("C1 may change; C2 stays." if not structured else answer(),
                Usage(input_tokens=10, output_tokens=20, turns=1, seconds=0.5))
    monkeypatch.setattr(revision, "_completion", complete)
    result = revision.revise(ctx, "critique-v2:model@http://local/v1", tmp_path / "out", 3)
    assert result.ok and result.usage.turns == 2 and result.usage.input_tokens == 20
    assert result.usage.output_tokens == 40 and result.usage.seconds == 1
    assert calls[0][1:] == (4096, False, 3)
    assert calls[1][1:] == (32748, True, 3)
    assert calls[1][0][1]["content"] == "C1 may change; C2 stays."
    assert "no tools" in calls[0][0][0]["content"]
    assert (tmp_path / "out/critique.md").read_text() == "C1 may change; C2 stays."


@pytest.mark.parametrize("payload", ["not json", answer(("C1",)), answer(("C1", "C1")),
                                     answer(("C1", "C2", "EXTRA"))])
def test_bad_model_output_is_a_persisted_failure(ctx, tmp_path, monkeypatch, payload):
    def complete(*args, **kwargs):
        return ("critique" if kwargs.get("structured") is False else payload, Usage(turns=1))
    monkeypatch.setattr(revision, "_completion", complete)
    result = revision.revise(ctx, "critique-v2:m@http://local", tmp_path / "out")
    assert not result.ok and result.revised is None and result.error
    assert not json.loads((tmp_path / "out/record.json").read_text())["ok"]


def test_empty_critique_stops_before_revision(ctx, tmp_path, monkeypatch):
    calls = []
    def complete(*args, **kwargs):
        calls.append(1)
        return "", Usage(turns=1)
    monkeypatch.setattr(revision, "_completion", complete)
    result = revision.revise(ctx, "critique-v2:m@http://local", tmp_path / "out")
    assert not result.ok and result.error == "empty critique" and len(calls) == 1


def test_v1_critique_is_one_call_and_accepts_what_it_gets(ctx, tmp_path, monkeypatch):
    """The v1 baseline is unchanged, so revisions recorded with it stay comparable."""
    calls = []
    def complete(spec, messages, seed, max_tokens, structured=True):
        calls.append((len(messages), max_tokens, structured))
        return answer(("C1",)), Usage(turns=1)
    monkeypatch.setattr(revision, "_completion", complete)
    result = revision.revise(ctx, "critique:m@http://local", tmp_path / "out")
    assert calls == [(1, 32768, True)] and not (tmp_path / "out/critique.md").exists()
    assert result.ok and [r.claim_id for r in result.revised.revisions] == ["C1"]


def test_v1_single_call_lets_server_errors_crash_the_job(ctx, tmp_path, monkeypatch):
    from openai import APIConnectionError
    def complete(*args, **kwargs):
        raise APIConnectionError(request=SimpleNamespace(method="POST", url="http://local"))
    monkeypatch.setattr(revision, "_completion", complete)
    with pytest.raises(APIConnectionError):
        revision.revise(ctx, "critique:m@http://local", tmp_path / "out")
    assert not (tmp_path / "out/record.json").exists()  # so --skip-existing retries it


@pytest.mark.parametrize("kind", ["agent", "agent-v2", "rerun"])
def test_agent_materials_and_instructions(ctx, tmp_path, monkeypatch, kind):
    if kind == "rerun":
        ctx = revision.RevisionContext(**{**ctx.__dict__, "task": SimpleNamespace(id="task", prompt="Analyze x")})
    def factory(spec, transcript_path, seed):
        assert spec == "react:m@http://local" and seed == 5
        def run(prompt, work, required_files):
            assert "Corrected x in row 0" in prompt
            assert (work / "corrected/nested/data.csv").read_text() == "x\n4\n"
            if kind.startswith("agent"):
                assert (work / "original/analysis.py").exists()
                assert json.loads((work / "original/results.json").read_text()) == ctx.original_results
                assert (work / "original/nested/data.csv").read_text() == "x\n2\n"
            if kind == "agent-v2":
                assert "First write `critique.md`" in prompt
                assert set(required_files) == {"critique.md", "revised_report.json"}
                (work / "critique.md").write_text("Check C1 by execution")
            elif kind == "agent":
                assert "critique.md" not in prompt and required_files == ("revised_report.json",)
            else:
                assert "Analyze x" in prompt and "from scratch" in prompt
                assert not (work / "original").exists()
            assert not list(work.rglob("gold.json"))
            assert not list(work.rglob("report.json"))
            (work / "revised_report.json").write_text(answer())
            return AgentResult(agent=spec, ok=True, final_message="done", usage=Usage(tool_calls=2))
        return SimpleNamespace(run=run)
    monkeypatch.setattr(revision, "make_agent", factory)
    result = revision.revise(ctx, f"{kind}:react:m@http://local", tmp_path / "out", 5)
    assert result.ok and result.usage.tool_calls == 2


@pytest.mark.parametrize("mode", ["missing", "invalid", "failed", "no_critique"])
def test_agent_failure_cannot_be_accepted(ctx, tmp_path, monkeypatch, mode):
    def run(prompt, work, required_files):
        if mode != "missing":
            (work / "revised_report.json").write_text("bad" if mode == "invalid" else answer())
        if mode != "no_critique":
            (work / "critique.md").write_text("critique")
        return AgentResult(agent="fake", ok=mode != "failed", error="timeout" if mode == "failed" else None,
                           final_message="", usage=Usage(turns=2))
    monkeypatch.setattr(revision, "make_agent", lambda *a, **kw: SimpleNamespace(run=run))
    result = revision.revise(ctx, "agent-v2:react:fake", tmp_path / "out")
    assert not result.ok and result.revised is None and result.error
    assert result.usage.turns == 2


def test_v1_agent_keeps_a_valid_report_after_an_agent_error(ctx, tmp_path, monkeypatch):
    def run(prompt, work, required_files):
        (work / "revised_report.json").write_text(answer())
        return AgentResult(agent="fake", ok=False, error="turn limit", final_message="", usage=Usage(turns=60))
    monkeypatch.setattr(revision, "make_agent", lambda *a, **kw: SimpleNamespace(run=run))
    result = revision.revise(ctx, "agent:react:fake", tmp_path / "out")
    assert result.ok and result.revised is not None and result.error == "turn limit"


def test_retrieval_selects_before_execution_and_only_shows_selected_outputs(ctx, tmp_path, monkeypatch):
    events = []
    original_retrieve = revision.retrieve
    def select(*args, **kwargs):
        events.append("select")
        assert args[2] is None and kwargs == {"exact_keys": True}
        return original_retrieve(*args, **kwargs)
    def rerun(script, inputs, dest, sandbox):
        events.append("execute")
        assert script == ctx.analysis_py and inputs == ctx.corrected_inputs
        return {"mean_x": 4, "n": 1, "secret_unselected_output": 999}
    def complete(spec, messages, seed, max_tokens, structured=True):
        text = messages[0]["content"]
        assert "mean_x: 2 -> 4" in text and "L1:" in text
        assert "secret_unselected_output" not in text
        return answer(), Usage(turns=1)
    monkeypatch.setattr(revision, "retrieve", select)
    monkeypatch.setattr(revision, "rerun", rerun)
    monkeypatch.setattr(revision, "_completion", complete)
    result = revision.revise(ctx, "retrieve-v2:m@http://local", tmp_path / "out")
    assert result.ok and events == ["select", "select", "execute"]
    assert json.loads((tmp_path / "out/retrieval.json").read_text())["C1"] == ["mean_x"]


def test_retrieval_execution_failure_does_not_invent_evidence(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(revision, "rerun", lambda *a: None)
    monkeypatch.setattr(revision, "_completion", lambda *a, **kw: pytest.fail("no model call on failed evidence"))
    result = revision.revise(ctx, "retrieve-v2:m@http://local", tmp_path / "out")
    assert not result.ok and result.revised is None and "re-execution failed" in result.error


def test_retrieval_missing_output_is_explicit(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(revision, "rerun", lambda *a: {})
    assert "mean_x: 2 -> (missing output)" in revision._evidence_section_v2(ctx, tmp_path / "out")


def test_v1_retrieval_evidence_format_is_unchanged(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(revision, "rerun", lambda *a: {"mean_x": 4, "n": 1})
    section = revision._evidence_section(ctx, tmp_path / "out")
    assert "  - mean_x: 2 -> 4   (code: results['mean_x'] = df.x.mean())" in section and "L1:" not in section
    assert not (tmp_path / "out/retrieval.json").exists()


@pytest.mark.parametrize("k", [0, -1])
def test_retrieval_rejects_invalid_top_k(k):
    with pytest.raises(ValueError, match="positive"):
        retrieve("x", {}, {}, "", k=k)


def test_retrieval_boundaries_ties_percentages_and_no_match():
    code = "mean_age_other = 10\nmean_age = 4\n"
    ev = retrieve("Mean age is 4.", {"mean_age": 4}, {"mean_age": 5}, code, k=1, exact_keys=True)
    assert ev[0].code == ("L2: mean_age = 4",) and ev[0].new == 5
    v1 = retrieve("Mean age is 4.", {"mean_age": 4}, {"mean_age": 5}, code, k=1)
    assert v1[0].code == ("mean_age_other = 10", "mean_age = 4")
    assert retrieve("25%", {"share": .25}, {}, "")[0].key == "share"
    assert retrieve("unrelated", {"value": True}, {}, "") == []
    args = ("2", {"a": 2, "b": 2}, {}, "")
    assert retrieve(*args, k=1) == retrieve(*args, k=1)
    assert len(retrieve(*args, k=1)) == 1


def test_unknown_method_is_rejected(ctx, tmp_path):
    with pytest.raises(ValueError, match="unknown method"):
        revision.revise(ctx, "unknown", tmp_path / "out")


@pytest.mark.parametrize("structured", [True, False])
def test_completion_forwards_endpoint_seed_schema_and_usage(monkeypatch, structured):
    observed = {}
    def create(**kwargs):
        observed.update(kwargs)
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=12, completion_tokens=8),
                               choices=[SimpleNamespace(message=SimpleNamespace(content="response"))])
    def client(**kwargs):
        observed["client"] = kwargs
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(revision, "OpenAI", client)
    content, usage = revision._completion("model@http://local/v1?thinking=off", [], 9, 123, structured)
    assert content == "response" and usage.input_tokens == 12 and usage.output_tokens == 8
    assert usage.turns == 1 and usage.seconds >= 0
    assert observed["seed"] == 9 and observed["max_tokens"] == 123
    assert observed["model"] == "model" and observed["client"]["base_url"] == "http://local/v1"
    assert observed["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert ("response_format" in observed) is structured


@pytest.mark.parametrize("new_value", [2, 4])
def test_retrieval_reexecutes_real_corrected_data(ctx, tmp_path, monkeypatch, new_value):
    """Exercise the real isolated evidence runner, not a mocked computation."""
    ctx.corrected_inputs["nested/data.csv"].write_text(f"x\n{new_value}\n")
    ctx.analysis_py.write_text(
        "import csv, json\n"
        "with open('nested/data.csv') as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "result = {'mean_x': sum(float(r['x']) for r in rows) / len(rows), 'n': len(rows)}\n"
        "with open('results.json', 'w') as f: json.dump(result, f)\n")
    def complete(spec, messages, seed, max_tokens, structured=True):
        assert f"mean_x: 2 -> {float(new_value)}" in messages[0]["content"]
        payload = json.loads(answer())
        if new_value == 2:
            payload["revisions"][0].update(label="keep", new_text=ctx.texts["C1"])
        return json.dumps(payload), Usage(turns=1)
    monkeypatch.setattr(revision, "_completion", complete)
    out = tmp_path / "out"
    result = revision.revise(ctx, "retrieve-v2:m@http://local", out)
    assert result.ok and result.usage.tool_calls == 1
    assert json.loads((out / "rerun/results.json").read_text())["mean_x"] == new_value
    assert ctx.original_inputs["nested/data.csv"].read_text() == "x\n2\n"
    assert json.loads((out / "rerun/_exec.json").read_text())["returncode"] == 0


@pytest.mark.parametrize("failure_turn", [1, 2])
def test_critique_transport_failure_preserves_completed_usage(ctx, tmp_path, monkeypatch, failure_turn):
    from openai import APIConnectionError
    calls = []
    def complete(*args, **kwargs):
        calls.append(1)
        if len(calls) == failure_turn:
            raise APIConnectionError(request=SimpleNamespace(method="POST", url="http://local"))
        return "critique", Usage(turns=1, output_tokens=12)
    monkeypatch.setattr(revision, "_completion", complete)
    result = revision.revise(ctx, "critique-v2:m@http://local", tmp_path / "out")
    assert not result.ok and result.revised is None and result.error
    assert result.usage.turns == failure_turn - 1


def test_sandbox_requests_process_and_network_isolation(tmp_path, monkeypatch):
    from claimrev.sandbox import Sandbox
    import claimrev.sandbox as module
    monkeypatch.setattr(module, "_require_user_scopes", lambda: None)
    observed = []
    def run(cmd, **kwargs):
        observed.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(module.subprocess, "run", run)
    assert Sandbox(max_tasks=32).run_script(tmp_path).ok
    command = observed[0]
    assert command[:4] == ["systemd-run", "--user", "--scope", "--quiet"]
    assert "TasksMax=32" in command and "-rn" in command
    assert "--pid" in command and "--kill-child" in command
