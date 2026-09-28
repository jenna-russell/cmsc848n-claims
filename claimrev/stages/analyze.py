"""Stage 1: an agent performs the original analysis; we freeze and validate it.

Output layout under ``<run>/<task>/analysis/``:
  work/          the agent's working directory
  frozen/        analysis.py, results.json (from our re-run), report.json (valid claims only)
  record.json    AnalysisRecord (agent usage, validation)
  transcript.*   the agent's transcript
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from pydantic import BaseModel, ValidationError

from claimrev.agents import AgentResult, make_agent
from claimrev.checks import CheckSyntaxError, check_keys, evaluate_check, render, template_keys
from claimrev.paths import PROMPTS_DIR
from claimrev.sandbox import Sandbox, fresh_copy, make_readonly, remove_tree
from claimrev.stability import fragile_claims
from claimrev.schema import Claim, ClaimType, Report, Results
from claimrev.tasks import Inputs, TaskSpec

MIN_CHECKABLE_CLAIMS = 3


class ClaimIssue(BaseModel):
    claim_id: str
    reason: str


class AnalysisValidation(BaseModel):
    ran: bool
    reproducible: bool
    matches_agent_results: bool
    valid_claims: list[str]
    dropped: list[ClaimIssue]
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.ran and self.reproducible and self.error is None


class AnalysisRecord(BaseModel):
    task_id: str
    agent: AgentResult
    validation: AnalysisValidation
    n_checkable: int

    @property
    def usable(self) -> bool:
        return self.validation.ok and self.n_checkable >= MIN_CHECKABLE_CLAIMS


def instructions(task: TaskSpec, files: Inputs) -> str:
    template = (PROMPTS_DIR / "analysis_contract.md").read_text()
    listing = "\n".join(f"- `{name}`" for name in files)
    return template.format(task_prompt=task.prompt, input_files=listing)


def run_analysis(task: TaskSpec, agent_spec: str, out: Path, sandbox: Sandbox, seed: int = 0) -> AnalysisRecord:
    files = task.inputs()
    work = fresh_copy(files, out / "work")
    for name in files:
        make_readonly(work / name)
    agent = make_agent(agent_spec, transcript_path=out / "transcript.jsonl", seed=seed)
    result = agent.run(instructions(task, files), work, required_files=("analysis.py", "results.json", "report.json"))
    validation, report, results = screen(task, *validate(work, files, out / "rerun", sandbox), work, out, sandbox)
    record = AnalysisRecord(task_id=task.id, agent=result, validation=validation,
                            n_checkable=sum(1 for c in report.claims if c.check) if report else 0)
    if report is not None and results is not None:
        _freeze(work, out / "frozen", report, results)
    (out / "record.json").write_text(record.model_dump_json(indent=2))
    return record


def revalidate(task: TaskSpec, out: Path, sandbox: Sandbox) -> AnalysisRecord:
    """Re-apply validation to an existing run (e.g. after tightening the rules) without re-running the agent."""
    old = AnalysisRecord.model_validate_json((out / "record.json").read_text())
    validation, report, results = screen(task, *validate(out / "work", task.inputs(), out / "rerun", sandbox),
                                         out / "work", out, sandbox)
    record = AnalysisRecord(task_id=task.id, agent=old.agent, validation=validation,
                            n_checkable=sum(1 for c in report.claims if c.check) if report else 0)
    if report is not None and results is not None:
        _freeze(out / "work", out / "frozen", report, results)
    (out / "record.json").write_text(record.model_dump_json(indent=2))
    return record


def screen(task: TaskSpec, validation: AnalysisValidation, report: Report | None, results: Results | None,
           work: Path, out: Path, sandbox: Sandbox) -> tuple[AnalysisValidation, Report | None, Results | None]:
    """Drop claims that reverse under random 5% subsamples, then judgment claims that lose their support."""
    if report is None or results is None or not validation.ok:
        return validation, report, results
    reasons = fragile_claims(task, report, work / "analysis.py", results, sandbox, out / "stability")
    kept = [c for c in report.claims if c.id not in reasons]
    ids = {c.id for c in kept}
    for c in [c for c in kept if c.type == ClaimType.JUDGMENT and not set(c.cites) <= ids]:
        reasons[c.id] = "judgment rests on a dropped claim"
    kept = [c for c in kept if c.id not in reasons]
    dropped = validation.dropped + [ClaimIssue(claim_id=cid, reason=r) for cid, r in reasons.items()]
    validation = validation.model_copy(update={"valid_claims": [c.id for c in kept], "dropped": dropped})
    return validation, Report(title=report.title, claims=kept), results


def same_results(a: object, b: object, rel_tol: float = 1e-9) -> bool:
    """Equal up to floating-point noise, such as the last-bit differences parallel reductions (n_jobs=-1) give
    from run to run; no claim is stated anywhere near that precision."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_results(a[k], b[k], rel_tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_results(x, y, rel_tol) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=rel_tol)
    return a == b


def validate(work: Path, inputs: Inputs, scratch: Path, sandbox: Sandbox
             ) -> tuple[AnalysisValidation, Report | None, Results | None]:
    def fail(msg: str) -> tuple[AnalysisValidation, None, None]:
        return AnalysisValidation(ran=False, reproducible=False, matches_agent_results=False,
                                  valid_claims=[], dropped=[], error=msg), None, None

    if not (work / "analysis.py").is_file():
        return fail("analysis.py missing")
    try:
        report = Report.model_validate_json((work / "report.json").read_text())
    except (FileNotFoundError, ValidationError, json.JSONDecodeError) as e:
        return fail(f"report.json invalid: {e}"[:2000])
    reruns = [rerun(work / "analysis.py", inputs, scratch / f"run{i}", sandbox) for i in (1, 2)]
    if any(r is None for r in reruns):
        return fail("analysis.py failed or wrote no results.json on re-run")
    results = reruns[0]
    agent_results = _load_json(work / "results.json")
    kept, dropped = [], []
    for claim in report.claims:
        reason = claim_issue(claim, results, {c.id for c in report.claims})
        (dropped.append(ClaimIssue(claim_id=claim.id, reason=reason)) if reason else kept.append(claim))
    validation = AnalysisValidation(ran=True, reproducible=same_results(reruns[0], reruns[1]),
                                    matches_agent_results=same_results(agent_results, results),
                                    valid_claims=[c.id for c in kept], dropped=dropped)
    return validation, Report(title=report.title, claims=kept), results


def rerun(script: Path, inputs: Inputs, dest: Path, sandbox: Sandbox) -> Results | None:
    """Run a frozen analysis on ``inputs`` in a fresh directory; return its results.json."""
    fresh_copy({**inputs, "analysis.py": script}, dest)
    exec_result = sandbox.run_script(dest)
    (dest / "_exec.json").write_text(exec_result.model_dump_json(indent=2))
    if not exec_result.ok:
        return None
    return _load_json(dest / "results.json")


def claim_issue(claim: Claim, results: Results, claim_ids: set[str]) -> str | None:
    try:
        render(claim.template, results)
    except (KeyError, ValueError, IndexError, TypeError) as e:
        return f"template does not render: {type(e).__name__}: {e}"
    if claim.type == ClaimType.JUDGMENT:
        missing = [c for c in claim.cites if c not in claim_ids]
        return f"judgment cites unknown claims {missing}" if missing or not claim.cites else None
    if claim.check is None:
        return None if claim.type == ClaimType.NUMERIC else "non-numeric claim without a check"
    try:
        unknown = check_keys(claim.check) - results.keys()
    except (CheckSyntaxError, SyntaxError) as e:
        return f"check does not parse: {e}"
    if unknown:
        return f"check uses unknown keys {sorted(unknown)}"
    if not check_keys(claim.check):
        return "check references no results, so it can never fail"
    outcome = evaluate_check(claim.check, results)
    if outcome.passed is not True:
        return f"check is not true on the original data ({outcome.error or 'False'})"
    if not (template_keys(claim.template) | check_keys(claim.check)):
        return "claim cites no results"
    return None


def _load_json(path: Path) -> Results | None:
    try:
        data = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _freeze(work: Path, dest: Path, report: Report, results: Results) -> None:
    """Write the frozen analysis. Files derived from it (no-export script, ladder) live alongside, so an unchanged
    analysis is left untouched and a changed one replaces the whole folder."""
    frozen = {"analysis.py": (work / "analysis.py").read_text(), "results.json": json.dumps(results, indent=2),
              "report.json": report.model_dump_json(indent=2)}
    if all((dest / name).exists() and (dest / name).read_text() == text for name, text in frozen.items()):
        return
    remove_tree(dest)
    dest.mkdir(parents=True)
    for name, text in frozen.items():
        (dest / name).write_text(text)
