"""Rebuild a run directory from the suite exported in git (the inverse of claimrev.export).

``suite/<run>/<task>/`` holds the frozen analysis and, per selected correction, the patch and the gold labels.
That is enough to restore everything revision methods read:

  runs/<run>/<task>/analysis/{record.json, frozen/{analysis.py, results.json, report.json}}
  runs/<run>/<task>/interventions/<id>/{intervention.json, data/, rerun/, gold.json}
  runs/<run>/<task>/interventions/selected.json

Nothing is trusted: the frozen analysis is re-run on the rebuilt original inputs and must reproduce the exported
results, and every correction is re-applied and re-labelled by re-execution and must reproduce the exported gold
labels. The outcome is written to ``runs/<run>/<task>/import_check.json``; a task that fails either check is
reported and its ``selected.json`` lists only the corrections that reproduced.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pydantic import BaseModel

from claimrev.sandbox import Sandbox
from claimrev.schema import GoldRevision, Intervention
from claimrev.stages.analyze import rerun, same_results
from claimrev.stages.intervene import label_candidate, load_tables
from claimrev.tasks import TaskSpec

FROZEN_FILES = ("analysis.py", "results.json", "report.json")


class ImportCheck(BaseModel):
    task_id: str
    analysis_reproduces: bool
    """The frozen analysis, re-run on the rebuilt original inputs, gives the exported results."""
    corrections: int
    reproduced: list[str]
    """Corrections whose re-derived gold labels equal the exported ones."""
    mismatched: dict[str, str]
    """Correction id -> what differs."""
    results_differing: dict[str, str] = {}
    """Outputs of the re-run original analysis that differ from the export beyond float noise (name -> old | new);
    cross-machine numeric drift shows up here even when every gold label still reproduces."""

    @property
    def ok(self) -> bool:
        return self.analysis_reproduces and not self.mismatched


def _gold_difference(old: GoldRevision, new: GoldRevision) -> str:
    """Empty if the two gold records agree on everything a score depends on."""
    if old.outcome != new.outcome:
        return f"outcome {old.outcome.value} -> {new.outcome.value}"
    a, b = {g.claim_id: g for g in old.labels}, {g.claim_id: g for g in new.labels}
    if set(a) != set(b):
        return f"claim ids differ: {sorted(set(a) ^ set(b))}"
    diffs = [f"{cid}: {field}" for cid in a for field in ("label", "new_text", "check_new")
             if getattr(a[cid], field) != getattr(b[cid], field)]
    return "; ".join(diffs)


def import_task(task: TaskSpec, suite_dir: Path, run_dir: Path, sandbox: Sandbox) -> ImportCheck | None:
    """Restore one task. Returns None if the suite has no export for it."""
    src = suite_dir / task.id
    if not all((src / name).exists() for name in FROZEN_FILES):
        return None
    base = run_dir / task.id
    frozen = base / "analysis" / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    for name in FROZEN_FILES:
        shutil.copy2(src / name, frozen / name)
    shutil.copy2(src / "record.json", base / "analysis" / "record.json")

    exported = json.loads((frozen / "results.json").read_text())
    again = rerun(frozen / "analysis.py", task.inputs(), base / "analysis" / "import_rerun", sandbox)
    reproduces = again is not None and same_results(exported, again)
    differing = {} if again is None else {k: f"{exported.get(k)!r} | {again.get(k)!r}"[:200] for k in exported
                                          if not same_results(exported.get(k), again.get(k))}

    out = base / "interventions"
    out.mkdir(exist_ok=True)
    tables = load_tables(task)
    reproduced: list[str] = []
    mismatched: dict[str, str] = {}
    ids = sorted(d.name for d in src.iterdir() if (d / "intervention.json").exists())
    for iid in ids:
        intervention = Intervention.model_validate_json((src / iid / "intervention.json").read_text())
        saved = GoldRevision.model_validate_json((src / iid / "gold.json").read_text())
        derived = label_candidate(task, frozen, intervention, out, sandbox, tables)
        diff = _gold_difference(saved, derived)
        if diff:
            mismatched[iid] = diff[:500]
        else:
            reproduced.append(iid)
    (out / "selected.json").write_text(json.dumps(reproduced, indent=2))
    check = ImportCheck(task_id=task.id, analysis_reproduces=reproduces, corrections=len(ids),
                        reproduced=reproduced, mismatched=mismatched, results_differing=differing)
    (base / "import_check.json").write_text(check.model_dump_json(indent=2))
    return check
