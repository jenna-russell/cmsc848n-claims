"""Stage 2: generate candidate corrections, label them by re-running the reference analysis,
and select a balanced set per task.

Output layout under ``<run>/<task>/interventions/``:
  <id>/intervention.json, <id>/data/ (corrected inputs), <id>/rerun/, <id>/gold.json
  selected.json   ids chosen for revision experiments
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from claimrev.generators import candidates
from claimrev.gold import gold_revision
from claimrev.sandbox import ExecResult, Sandbox
from claimrev.schema import GoldRevision, Intervention, InterventionOutcome, Report
from claimrev.stages.analyze import rerun
from claimrev.tables import TextTable
from claimrev.tasks import TaskSpec

QUOTA = {InterventionOutcome.NULL: 1, InterventionOutcome.NUMBERS_ONLY: 2, InterventionOutcome.FLIP: 3}


def corrected_inputs(task: TaskSpec, intervention: Intervention, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    patches = intervention.patches_by_file()
    for f in task.data_files():
        target = dest / f.name
        if f.name in patches:
            TextTable.load(f, task.patch_file(f.name)).apply_all(patches[f.name]).write(target)
        else:
            shutil.copy2(f, target)
        out.append(target)
    return out


def label_candidate(task: TaskSpec, frozen: Path, intervention: Intervention, out: Path,
                    sandbox: Sandbox) -> GoldRevision:
    d = out / intervention.id
    d.mkdir(parents=True, exist_ok=True)
    (d / "intervention.json").write_text(intervention.model_dump_json(indent=2))
    inputs = corrected_inputs(task, intervention, d / "data")
    new = rerun(frozen / "analysis.py", inputs, d / "rerun", sandbox)
    report = Report.model_validate_json((frozen / "report.json").read_text())
    old = json.loads((frozen / "results.json").read_text())
    gold = gold_revision(task.id, intervention.id, report, old, new)
    (d / "gold.json").write_text(gold.model_dump_json(indent=2))
    return gold


def run_interventions(task: TaskSpec, analysis_dir: Path, out: Path, sandbox: Sandbox,
                      workers: int = 32, seed: int = 0) -> list[str]:
    frozen = analysis_dir / "frozen"
    paths = {f.name: f for f in task.data_files()}
    cands = [c for spec in task.patch_files
             for c in candidates(TextTable.load(paths[spec.name], spec), spec.name, frozen / "analysis.py", seed=seed)]
    with ThreadPoolExecutor(workers) as pool:
        golds = list(pool.map(lambda c: label_candidate(task, frozen, c, out, sandbox), cands))
    selected = select(golds)
    (out / "selected.json").write_text(json.dumps(selected, indent=2))
    (out / "summary.json").write_text(json.dumps({g.intervention_id: g.outcome for g in golds}, indent=2))
    return selected


def regold(task: TaskSpec, analysis_dir: Path, out: Path) -> int:
    """Recompute gold labels from saved re-run results (after changing the labeling rules)."""
    frozen = analysis_dir / "frozen"
    report = Report.model_validate_json((frozen / "report.json").read_text())
    old = json.loads((frozen / "results.json").read_text())
    n = 0
    for d in sorted(p for p in out.iterdir() if (p / "intervention.json").exists()):
        exec_ok = ExecResult.model_validate_json((d / "rerun" / "_exec.json").read_text()).ok
        new = json.loads((d / "rerun" / "results.json").read_text()) if exec_ok else None
        gold = gold_revision(task.id, d.name, report, old, new)
        (d / "gold.json").write_text(gold.model_dump_json(indent=2))
        n += 1
    return n


def select(golds: list[GoldRevision], quota: dict[InterventionOutcome, int] = QUOTA) -> list[str]:
    """Up to ``quota`` per outcome, taking one per generator family before repeating a family."""
    chosen: list[str] = []
    for outcome, k in quota.items():
        pool = sorted(g.intervention_id for g in golds if g.outcome == outcome)
        families: dict[str, list[str]] = {}
        for gid in pool:
            families.setdefault(gid.split("_")[0].split("@")[0], []).append(gid)
        picked: list[str] = []
        while len(picked) < k and any(families.values()):
            for fam in sorted(families):
                if families[fam] and len(picked) < k:
                    picked.append(families[fam].pop(0))
        chosen += picked
    return chosen
