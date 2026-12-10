"""Stage 3: revision methods.

Method specs:
  none                     B0: return the report unchanged
  critique:<endpoint>      B2a: one LLM call with the report and changelog, no tools
  retrieve:<endpoint>      B3: re-run the analysis on corrected inputs, retrieve per-claim evidence (outputs +
                           code lines), then one LLM call revises the report
  agent:<agent-spec>       B2b: tool-using agent with original code/outputs and corrected inputs
  critique-v2 / agent-v2 / retrieve-v2   the same baselines as in the proposal (docs/baselines.md): an explicit
                           critique before revising (critique.md for the agent), evidence chosen before the
                           corrected values are seen with numbered code lines, and stricter validation (every claim
                           id exactly once; a failed agent run is a failure). The v1 methods above are unchanged so
                           results recorded with them stay comparable.
  notrace:<agent-spec>     tool-using agent with original and corrected inputs but no analysis code or outputs:
                           it must reconstruct how each claim was computed
  rerun:<agent-spec>       B1: redo the analysis from scratch on corrected inputs, then revise
  depgraph:<endpoint>      RQ2 method: link claims to outputs, verify, re-execute, decide by checks, rewrite flagged
  depgraph-shuffle / depgraph-nocheck / reexec:<endpoint>   RQ3 ablations (see claimrev.methods.depgraph)
  agent-noexport:<agent-spec>    tool-using agent with the script stripped of named outputs (see claimrev.noexport)
  depgraph-noexport:<agent-spec> compile method with that script visible
  depgraph-notrace:<agent-spec>  no-trace method: an agent compiles the claims into a verified program once per
                           report (cached), which is re-run on corrected inputs (see claimrev.methods.compiled)
  agent-stale / depgraph-stale:<agent-spec>    provenance level 3: only a stale draft of the script (claimrev.ladder)
  agent-buried / depgraph-buried:<agent-spec>  provenance level 2: the script buried among decoys (claimrev.ladder)
An endpoint is ``<served-model>@<url>[?opts]`` (see claimrev.agents.parse_endpoint).
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from openai import APIError, OpenAI
from pydantic import BaseModel, ValidationError

from claimrev.llm import OFFLINE, client_for
from claimrev.agents import Usage, make_agent, parse_endpoint
from claimrev.checks import render
from claimrev.ladder import buried_scripts, stale_script
from claimrev.methods.compiled import Reference, revise_by_compiling
from claimrev.methods.depgraph import revise_with_graph
from claimrev.paths import PROMPTS_DIR
from claimrev.retrieval import retrieve
from claimrev.sandbox import Sandbox, make_readonly, remove_tree
from claimrev.schema import ClaimRevision, Intervention, Report, Results, RevisedReport, RevisionLabel
from claimrev.stages.analyze import rerun
from claimrev.data_sources import inputs_in
from claimrev.tasks import Inputs, TaskSpec

NO_TOOLS = """## How to work

You cannot run code or open files. Reason from the report and the description of the correction.
Reply with the JSON object only (no file)."""

SELF_CRITIQUE = """First write `critique.md`: review each original claim against the correction,
identify possible stale values, direction/significance changes, and downstream recommendations.
Distinguish observations from guesses. Then inspect and re-execute the available code as needed,
and write `revised_report.json`. If execution or output validation fails, reflect on that observable
feedback and repair the result. Never invent an expected label or use hidden reference checks."""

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

NO_EXPORT = """## Materials in the current directory

- `original/`: the original input files and `analysis.py`, the script that produced the report. It computes
  everything but exports nothing under meaningful names (its outputs use opaque ids and its export goes to
  /dev/null), so you must find where each of the report's numbers is computed.
- `corrected/`: the corrected input files.

You may read the script and write and run Python scripts, for example an instrumented copy of it that reads
from `corrected/`."""

STALE = """## Materials in the current directory

- `original/`: the original input files and `analysis.py`, a script from the analyst's working folder. It may be
  an older version of the script that produced the report and may not reproduce every number in it. Its
  outputs were not saved.
- `corrected/`: the corrected input files.

You may read files and write and run Python scripts, for example a copy of `analysis.py` that reads from
`corrected/`."""

BURIED = """## Materials in the current directory

- `original/`: the original input files and `scripts/`, the Python scripts from the analyst's working folder:
  drafts and possibly other analyses of the same data. The script that produced the report is among them, but
  nothing records which one, and no outputs were saved. Each script reads its input files from its current
  working directory.
- `corrected/`: the corrected input files.

You may read files and write and run Python scripts."""

RERUN = """## Materials in the current directory

- `corrected/`: the corrected input files. You do not have the original code or outputs.

The original analysis task was:

{task_prompt}

Redo the analysis from scratch on the corrected inputs: write and run your own script. Then compare
your findings with each claim of the original report and revise it."""


Trace = Literal["full", "noexport", "stale", "buried", "none"]
"""What the reviser gets of the original analysis: script and outputs, the script without named outputs, a stale
draft, the script among decoys, or nothing."""
AGENT_SETTINGS: dict[str, tuple[str, Trace]] = {
    "agent": (WITH_TOOLS, "full"), "agent-v2": (WITH_TOOLS, "full"), "notrace": (NO_TRACE, "none"),
    "agent-noexport": (NO_EXPORT, "noexport"),
    "agent-stale": (STALE, "stale"), "agent-buried": (BURIED, "buried")}
V2_METHODS = {"critique-v2", "retrieve-v2", "agent-v2"}
"""Baselines whose output must contain every claim id exactly once (the v1 methods accept what they get)."""
COMPILE_SETTINGS: dict[str, Trace] = {
    "depgraph-notrace": "none", "depgraph-noexport": "noexport", "depgraph-stale": "stale", "depgraph-buried": "buried"}


class RevisionRecord(BaseModel):
    task_id: str
    intervention_id: str
    method: str
    seed: int = 0
    ok: bool
    revised: RevisedReport | None
    usage: Usage
    error: str | None = None


@dataclass(frozen=True)
class RevisionContext:
    """Everything a revision method may see. ``texts`` is the report being revised (claim id -> sentence)."""

    task: TaskSpec
    intervention_id: str
    title: str
    texts: dict[str, str]
    changelog: str
    original_inputs: Inputs
    corrected_inputs: Inputs
    analysis_py: Path
    original_results: Results

    def report_text(self) -> str:
        return "\n".join([f"**{self.title}**", "", *(f"- {cid}: {t}" for cid, t in self.texts.items())])


def rendered_report(report: Report, results: dict) -> str:
    lines = [f"**{report.title}**", ""]
    lines += [f"- {c.id}: {render(c.template, results)}" for c in report.claims]
    return "\n".join(lines)


ChangelogMode = Literal["full", "vague", "silent"]


def changelog_text(intervention: Intervention, mode: ChangelogMode) -> str:
    """What the reviser is told: the full changelog, only which file(s) changed, or only that data changed."""
    if mode == "full":
        return intervention.changelog
    if mode == "vague":
        files = sorted({intervention.file, *(m.file for m in intervention.more)})
        return f"The data provider delivered a corrected version of {', '.join(files)}."
    return "A corrected version of the input data has been provided."


def context_for(task: TaskSpec, frozen: Path, idir: Path, changelog: ChangelogMode = "full") -> RevisionContext:
    """Context for a single correction of the frozen reference report."""
    report = Report.model_validate_json((frozen / "report.json").read_text())
    results = json.loads((frozen / "results.json").read_text())
    intervention = Intervention.model_validate_json((idir / "intervention.json").read_text())
    return RevisionContext(
        task=task, intervention_id=intervention.id, title=report.title,
        texts={c.id: render(c.template, results) for c in report.claims},
        changelog=changelog_text(intervention, changelog),
        original_inputs=task.inputs(), corrected_inputs=inputs_in(idir / "data"),
        analysis_py=frozen / "analysis.py", original_results=results)


def run_revision(task: TaskSpec, frozen: Path, idir: Path, method: str, out: Path, seed: int = 0,
                 changelog: ChangelogMode = "full") -> RevisionRecord:
    return revise(context_for(task, frozen, idir, changelog), method, out, seed)


def revise(ctx: RevisionContext, method: str, out: Path, seed: int = 0) -> RevisionRecord:
    kind, _, spec = method.partition(":")
    base = dict(task_id=ctx.task.id, intervention_id=ctx.intervention_id, method=method, seed=seed)
    if kind == "none":
        keep = [ClaimRevision(claim_id=cid, label=RevisionLabel.KEEP, new_text=t) for cid, t in ctx.texts.items()]
        record = RevisionRecord(**base, ok=True, revised=RevisedReport(revisions=keep), usage=Usage())
    elif kind == "critique":
        record = _single_call(base, spec, _prompt(ctx, NO_TOOLS), seed)
    elif kind == "critique-v2":
        record = _self_critique(base, spec, ctx, out, seed)
    elif kind == "retrieve":
        record = _single_call(base, spec, _prompt(ctx, _evidence_section(ctx, out)), seed)
    elif kind == "retrieve-v2":
        start = time.monotonic()
        try:
            section = _evidence_section_v2(ctx, out)
            evidence_seconds = time.monotonic() - start
            record = _single_call(base, spec, _prompt(ctx, section), seed, catch_api_errors=True)
            record.usage += Usage(tool_calls=1, seconds=evidence_seconds)
        except (RuntimeError, OSError) as e:
            record = RevisionRecord(**base, ok=False, revised=None,
                                    usage=Usage(tool_calls=1, seconds=time.monotonic() - start),
                                    error=str(e)[:2000])
    elif kind in ("depgraph", "depgraph-shuffle", "depgraph-nocheck", "reexec"):
        variant = {"depgraph": "full", "depgraph-shuffle": "shuffle", "depgraph-nocheck": "nocheck", "reexec": "reexec"}[kind]
        try:
            revised, usage, diag = revise_with_graph(ctx.texts, ctx.changelog, ctx.analysis_py, ctx.original_results,
                                                     ctx.corrected_inputs, out, spec, seed, variant, rerun)
            out.mkdir(parents=True, exist_ok=True)
            (out / "graph.json").write_text(json.dumps(diag, indent=2, default=str))
            record = RevisionRecord(**base, ok=True, revised=revised, usage=usage)
        except (ValidationError, json.JSONDecodeError) as e:
            record = RevisionRecord(**base, ok=False, revised=None, usage=Usage(), error=f"linking failed: {e}"[:2000])
    elif kind in COMPILE_SETTINGS:
        trace = COMPILE_SETTINGS[kind]
        reference = None if trace == "none" else Reference(setting=trace, files=_trace_files(ctx, trace))
        revised, usage, diag = revise_by_compiling(ctx.texts, ctx.title, ctx.changelog, ctx.original_inputs,
                                                   ctx.corrected_inputs, out, spec, seed, rerun, reference,
                                                   cache_root=ctx.analysis_py.parent.parent / "_compiled")
        out.mkdir(parents=True, exist_ok=True)
        (out / "graph.json").write_text(json.dumps(diag, indent=2, default=str))
        record = RevisionRecord(**base, ok=revised is not None, revised=revised, usage=usage,
                                error=diag.get("error"))
    elif kind in AGENT_SETTINGS or kind == "rerun":
        section, trace = (AGENT_SETTINGS[kind] if kind != "rerun"
                          else (RERUN.format(task_prompt=ctx.task.prompt), "none"))
        v2 = kind == "agent-v2"
        if v2:
            section += "\n\n" + SELF_CRITIQUE
        work = _workdir(ctx, out / "work", with_inputs=kind != "rerun", trace=trace)
        agent = make_agent(spec, transcript_path=out / "transcript.jsonl", seed=seed)
        required = ("critique.md", "revised_report.json") if v2 else ("revised_report.json",)
        result = agent.run(_prompt(ctx, section), work, required_files=required)
        revised, error = _parse(work / "revised_report.json")
        if v2 and not (work / "critique.md").is_file():
            error = "critique.md missing"
        # v1 keeps a parseable report even when the agent ended with an error, as every recorded v1 run did
        ok = revised is not None and (not v2 or (result.ok and error is None))
        record = RevisionRecord(**base, ok=ok, revised=revised, usage=result.usage, error=error or result.error)
    else:
        raise ValueError(f"unknown method {method}")
    if record.revised is not None and kind in V2_METHODS:
        ids = [r.claim_id for r in record.revised.revisions]
        if len(ids) != len(set(ids)) or set(ids) != set(ctx.texts):
            record.ok, record.error = False, "revision must contain each original claim exactly once"
        if not record.ok:
            record.revised = None
    out.mkdir(parents=True, exist_ok=True)
    (out / "record.json").write_text(record.model_dump_json(indent=2))
    return record


def _prompt(ctx: RevisionContext, section: str) -> str:
    return (PROMPTS_DIR / "revise.md").read_text().format(
        report=ctx.report_text(), changelog=ctx.changelog, method_section=section)


def _evidence_section(ctx: RevisionContext, out: Path) -> str:
    new = rerun(ctx.analysis_py, ctx.corrected_inputs, out / "rerun", Sandbox())
    code = ctx.analysis_py.read_text()
    blocks = []
    for cid, sentence in ctx.texts.items():
        ev = retrieve(sentence, ctx.original_results, new, code)
        lines = [f"  - {e.key}: {e.old!r} -> {e.new!r}" + (f"   (code: {' | '.join(e.code)})" if e.code else "")
                 for e in ev] or ["  - (no matching outputs found)"]
        blocks.append(f"{cid}: {sentence}\n" + "\n".join(lines))
    return EVIDENCE.format(evidence="\n\n".join(blocks))


def _evidence_section_v2(ctx: RevisionContext, out: Path) -> str:
    code = ctx.analysis_py.read_text()
    # Select using only old evidence; corrected values must not influence ranking.
    selected = {cid: retrieve(sentence, ctx.original_results, None, code, exact_keys=True)
                for cid, sentence in ctx.texts.items()}
    new = rerun(ctx.analysis_py, ctx.corrected_inputs, out / "rerun", Sandbox())
    if new is None:
        raise RuntimeError("retrieval evidence re-execution failed; see rerun/_exec.json")
    blocks = []
    diagnostics = {}
    for cid, sentence in ctx.texts.items():
        ev = selected[cid]
        diagnostics[cid] = [e.key for e in ev]
        lines = [f"  - {e.key}: {e.old!r} -> " + (repr(new[e.key]) if e.key in new else "(missing output)")
                 + (f"   (code: {' | '.join(e.code)})" if e.code else "")
                 for e in ev] or ["  - (no matching outputs found)"]
        blocks.append(f"{cid}: {sentence}\n" + "\n".join(lines))
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval.json").write_text(json.dumps(diagnostics, indent=2))
    return EVIDENCE.format(evidence="\n\n".join(blocks))


def _noexport_script(ctx: RevisionContext) -> Path:
    path = ctx.analysis_py.parent / "analysis_noexport.py"
    status = json.loads((ctx.analysis_py.parent / "noexport.json").read_text()) if path.exists() else {"ok": False}
    if not status.get("ok"):
        raise ValueError("no verified no-export script; run `claimrev noexport` first")
    return path


def _trace_files(ctx: RevisionContext, trace: Trace) -> dict[str, Path]:
    """Analysis code placed under original/ (path under original/ -> source file)."""
    frozen = ctx.analysis_py.parent
    if trace == "full":
        return {"analysis.py": ctx.analysis_py}
    if trace == "noexport":
        return {"analysis.py": _noexport_script(ctx)}
    if trace == "stale":
        return {"analysis.py": stale_script(frozen)}
    if trace == "buried":
        return {f"scripts/{p.name}": p for p in buried_scripts(frozen)}
    return {}


def _workdir(ctx: RevisionContext, work: Path, with_inputs: bool, trace: Trace) -> Path:
    """corrected/ always; original/ gets the original inputs plus the analysis code for ``trace`` (and, for
    "full", the original outputs)."""
    remove_tree(work)
    (work / "corrected").mkdir(parents=True)
    _copy_into(work / "corrected", ctx.corrected_inputs)
    make_readonly(work / "corrected")
    if with_inputs:
        _copy_into(work / "original", {**ctx.original_inputs, **_trace_files(ctx, trace)})
        if trace == "full":
            (work / "original" / "results.json").write_text(json.dumps(ctx.original_results, indent=2))
        make_readonly(work / "original")
    return work


def _copy_into(folder: Path, files: dict[str, Path]) -> None:
    for name, src in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, folder / name)


def _parse(path: Path) -> tuple[RevisedReport | None, str | None]:
    try:
        return RevisedReport.model_validate_json(path.read_text()), None
    except FileNotFoundError:
        return None, "revised_report.json missing"
    except (ValidationError, json.JSONDecodeError) as e:
        return None, f"revised_report.json invalid: {e}"[:2000]


def _completion(spec: str, messages: list[dict], seed: int, max_tokens: int,
                structured: bool = True) -> tuple[str, Usage]:
    """One observable model turn; shared by critique and revision, without tools or gold."""
    ep = parse_endpoint(spec)
    client = (client_for(ep.url) if ep.url.startswith(OFFLINE)
              else OpenAI(base_url=ep.url, api_key="local", timeout=1800))
    start = time.monotonic()
    options = {"response_format": {"type": "json_schema", "json_schema": {
        "name": "revised_report", "schema": RevisedReport.model_json_schema()}}} if structured else {}
    resp = client.chat.completions.create(
        model=ep.model, messages=messages, temperature=1.0, seed=seed,
        max_tokens=max_tokens, extra_body=ep.extra_body, **options)
    usage = Usage(input_tokens=resp.usage.prompt_tokens, output_tokens=resp.usage.completion_tokens,
                  turns=1, seconds=time.monotonic() - start)
    return resp.choices[0].message.content or "", usage


def _self_critique(base: dict, spec: str, ctx: RevisionContext, out: Path, seed: int) -> RevisionRecord:
    prompt = _prompt(ctx, NO_TOOLS)
    messages = [{"role": "user", "content": prompt + "\n\nBefore revising, critique each claim. "
                 "Return only the critique, not JSON. Identify what the changelog could affect, "
                 "including downstream conclusions, and distinguish observations from uncertainty. "
                 "You have no tools, new computed results, or reference feedback."}]
    try:
        critique, first = _completion(spec, messages, seed, 4096, structured=False)
    except APIError as e:
        return RevisionRecord(**base, ok=False, revised=None, usage=Usage(), error=str(e)[:2000])
    out.mkdir(parents=True, exist_ok=True)
    (out / "critique.md").write_text(critique)
    if not critique.strip():
        return RevisionRecord(**base, ok=False, revised=None, usage=first, error="empty critique")
    messages += [{"role": "assistant", "content": critique},
                 {"role": "user", "content": "Now revise using your critique. "
                  "It is self-feedback, not verified evidence. Return only the required JSON."}]
    # Both stages share the previous 32768 generated-token allowance.
    try:
        content, second = _completion(spec, messages, seed, 32768 - first.output_tokens)
    except APIError as e:
        return RevisionRecord(**base, ok=False, revised=None, usage=first, error=str(e)[:2000])
    return _response_record(base, content, first + second)


def _single_call(base: dict, spec: str, prompt: str, seed: int, catch_api_errors: bool = False) -> RevisionRecord:
    """v1 lets a server error propagate (the job crashes, writes no record and is retried by --skip-existing);
    v2 records it as a failed revision."""
    try:
        content, usage = _completion(spec, [{"role": "user", "content": prompt}], seed, 32768)
    except APIError as e:
        if not catch_api_errors:
            raise
        return RevisionRecord(**base, ok=False, revised=None, usage=Usage(), error=str(e)[:2000])
    return _response_record(base, content, usage)


def _response_record(base: dict, content: str, usage: Usage) -> RevisionRecord:
    try:
        revised = RevisedReport.model_validate_json(content)
        return RevisionRecord(**base, ok=True, revised=revised, usage=usage)
    except (ValidationError, json.JSONDecodeError) as e:
        return RevisionRecord(**base, ok=False, revised=None, usage=usage, error=str(e)[:2000])
