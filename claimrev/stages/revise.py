"""Stage 3: revision methods.

Method specs:
  none                     B0: return the report unchanged
  critique:<model>@<url>   B2a: one LLM call with the report and changelog, no tools
  agent:<agent-spec>       B2b: tool-using agent with original code/outputs and corrected inputs
  rerun:<agent-spec>       B1: redo the analysis from scratch on corrected inputs, then revise
  notrace:<agent-spec>     tool-using agent with original and corrected inputs but no analysis code or outputs:
                           it must reconstruct how each claim was computed
  retrieve:<model>@<url>   B3: re-run the analysis on corrected inputs, retrieve per-claim evidence (outputs +
                           code lines), then one LLM call revises the report
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from claimrev.agents import Usage, make_agent
from claimrev.agents.react import SAMPLING
from claimrev.checks import render
from claimrev.paths import PROMPTS_DIR
from claimrev.retrieval import retrieve
from claimrev.sandbox import Sandbox, make_readonly, remove_tree
from claimrev.stages.analyze import rerun
from claimrev.schema import ClaimRevision, Intervention, Report, RevisedReport, RevisionLabel
from claimrev.tasks import TaskSpec

NO_TOOLS = """## How to work

You cannot run code or open files. Reason from the report and the description of the correction.
Reply with the JSON object only (no file)."""

WITH_TOOLS = """## Materials in the current directory

- `original/`: the original input files, `analysis.py` (the script that produced the report's
  numbers) and `results.json` (its outputs).
- `corrected/`: the corrected input files.

You may read files and write and run Python scripts, for example a copy of `analysis.py` that
reads from `corrected/`."""

NO_TRACE = """## Materials in the current directory

- `original/`: the original input files the report was computed from.
- `corrected/`: the corrected input files.

The code that produced the report is not available. Work out how each claim's numbers were computed from
the original data (reproduce them), then recompute them on the corrected data. You may write and run
Python scripts."""

EVIDENCE = """## Evidence

The original analysis was re-run on the corrected data. For each claim, these are the analysis outputs
that look most relevant (value before -> after the correction) and the code lines that compute them:

{evidence}

You cannot run code. Revise using this evidence and reply with the JSON object only (no file)."""

RERUN = """## Materials in the current directory

- `corrected/`: the corrected input files. You do not have the original code or outputs.

The original analysis task was:

{task_prompt}

Redo the analysis from scratch on the corrected inputs: write and run your own script. Then compare
your findings with each claim of the original report and revise it."""


class RevisionRecord(BaseModel):
    task_id: str
    intervention_id: str
    method: str
    seed: int = 0
    ok: bool
    revised: RevisedReport | None
    usage: Usage
    error: str | None = None


def rendered_report(report: Report, results: dict) -> str:
    lines = [f"**{report.title}**", ""]
    lines += [f"- {c.id}: {render(c.template, results)}" for c in report.claims]
    return "\n".join(lines)


def run_revision(task: TaskSpec, frozen: Path, idir: Path, method: str, out: Path, seed: int = 0) -> RevisionRecord:
    report = Report.model_validate_json((frozen / "report.json").read_text())
    results = json.loads((frozen / "results.json").read_text())
    intervention = Intervention.model_validate_json((idir / "intervention.json").read_text())
    text = rendered_report(report, results)
    kind, _, spec = method.partition(":")
    base = dict(task_id=task.id, intervention_id=intervention.id, method=method, seed=seed)
    if kind == "none":
        keep = [ClaimRevision(claim_id=c.id, label=RevisionLabel.KEEP, new_text=render(c.template, results))
                for c in report.claims]
        record = RevisionRecord(**base, ok=True, revised=RevisedReport(revisions=keep), usage=Usage())
    elif kind == "critique":
        record = _critique(base, spec, _prompt(text, intervention, NO_TOOLS), seed)
    elif kind == "retrieve":
        new = rerun(frozen / "analysis.py", sorted((idir / "data").iterdir()), out / "rerun", Sandbox())
        code = (frozen / "analysis.py").read_text()
        blocks = []
        for c in report.claims:
            sentence = render(c.template, results)
            ev = retrieve(sentence, results, new, code)
            lines = [f"  - {e.key}: {e.old!r} -> {e.new!r}" + (f"   (code: {' | '.join(e.code)})" if e.code else "")
                     for e in ev] or ["  - (no matching outputs found)"]
            blocks.append(f"{c.id}: {sentence}\n" + "\n".join(lines))
        section = EVIDENCE.format(evidence="\n\n".join(blocks))
        record = _critique(base, spec, _prompt(text, intervention, section), seed)
    elif kind in ("agent", "rerun", "notrace"):
        section = {"agent": WITH_TOOLS, "notrace": NO_TRACE, "rerun": RERUN.format(task_prompt=task.prompt)}[kind]
        work = _workdir(task, frozen, idir, out / "work", with_inputs=kind != "rerun", with_trace=kind == "agent")
        agent = make_agent(spec, transcript_path=out / "transcript.jsonl", seed=seed)
        result = agent.run(_prompt(text, intervention, section), work, required_files=("revised_report.json",))
        revised, error = _parse(work / "revised_report.json")
        record = RevisionRecord(**base, ok=revised is not None, revised=revised, usage=result.usage,
                                error=error or result.error)
    else:
        raise ValueError(f"unknown method {method}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "record.json").write_text(record.model_dump_json(indent=2))
    return record


def _prompt(report_text: str, intervention: Intervention, section: str) -> str:
    return (PROMPTS_DIR / "revise.md").read_text().format(
        report=report_text, changelog=intervention.changelog, method_section=section)


def _workdir(task: TaskSpec, frozen: Path, idir: Path, work: Path, with_inputs: bool, with_trace: bool) -> Path:
    """corrected/ always; original/ gets the original inputs, and the analysis trace only if ``with_trace``."""
    remove_tree(work)
    shutil.copytree(idir / "data", work / "corrected")
    make_readonly(work / "corrected")
    if with_inputs:
        (work / "original").mkdir()
        for f in task.data_files():
            shutil.copy2(f, work / "original" / f.name)
        if with_trace:
            for name in ("analysis.py", "results.json"):
                shutil.copy2(frozen / name, work / "original" / name)
        make_readonly(work / "original")
    return work


def _parse(path: Path) -> tuple[RevisedReport | None, str | None]:
    try:
        return RevisedReport.model_validate_json(path.read_text()), None
    except FileNotFoundError:
        return None, "revised_report.json missing"
    except (ValidationError, json.JSONDecodeError) as e:
        return None, f"revised_report.json invalid: {e}"[:2000]


def _critique(base: dict, spec: str, prompt: str, seed: int) -> RevisionRecord:
    model, _, url = spec.partition("@")
    client = OpenAI(base_url=url, api_key="local", timeout=1800)
    start = time.monotonic()
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], temperature=1.0, seed=seed,
        max_tokens=32768, extra_body=dict(SAMPLING), response_format={"type": "json_schema", "json_schema": {
            "name": "revised_report", "schema": RevisedReport.model_json_schema()}})
    usage = Usage(input_tokens=resp.usage.prompt_tokens, output_tokens=resp.usage.completion_tokens,
                  turns=1, seconds=time.monotonic() - start)
    try:
        revised = RevisedReport.model_validate_json(resp.choices[0].message.content or "")
        return RevisionRecord(**base, ok=True, revised=revised, usage=usage)
    except (ValidationError, json.JSONDecodeError) as e:
        return RevisionRecord(**base, ok=False, revised=None, usage=usage, error=str(e)[:2000])
