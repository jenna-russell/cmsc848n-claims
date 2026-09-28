"""Stage 2: generate candidate corrections, label them by re-running the reference analysis,
and select a balanced set per task.

Output layout under ``<run>/<task>/interventions/``:
  <id>/intervention.json, <id>/data/ (corrected inputs), <id>/rerun/, <id>/gold.json
  selected.json   ids chosen for revision experiments
  writer_check.json  whether rewriting the inputs without corrections leaves the analysis unchanged
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from pydantic import BaseModel

from claimrev.generators import candidates
from claimrev.gold import gold_revision
from claimrev.sandbox import ExecResult, Sandbox
from claimrev.schema import GoldRevision, Intervention, InterventionOutcome, Patch, Report
from claimrev.stages.analyze import rerun, same_results
from claimrev.tables import Table, load_table
from claimrev.tasks import Inputs, TaskSpec

QUOTA = {InterventionOutcome.NULL: 1, InterventionOutcome.NUMBERS_ONLY: 2, InterventionOutcome.FLIP: 3}


Tables = dict[str, Table]
"""A task's patchable input files, loaded (by relative path)."""


def load_tables(task: TaskSpec) -> Tables:
    inputs = task.inputs()
    return {spec.name: load_table(inputs[spec.name], spec) for spec in task.patch_files}


def corrected_inputs(task: TaskSpec, intervention: Intervention, dest: Path, tables: Tables | None = None) -> Inputs:
    return write_inputs(task, intervention.patches_by_file(), dest, tables)


def write_inputs(task: TaskSpec, patches: dict[str, list[Patch]], dest: Path, tables: Tables | None = None) -> Inputs:
    """Write an input folder with ``patches`` (by file) applied; other files are copied unchanged."""
    tables = tables if tables is not None else load_tables(task)
    out: Inputs = {}
    for name, f in task.inputs().items():
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name in patches:
            tables[name].apply_all(patches[name]).write(target)
        else:
            shutil.copy2(f, target)
        out[name] = target
    return out


class WriterCheck(BaseModel):
    ok: bool
    reason: str = ""


def check_writer(task: TaskSpec, frozen: Path, tables: Tables, out: Path, sandbox: Sandbox) -> WriterCheck:
    """Corrections are only meaningful if rewriting a file changes nothing but the patched records: every
    patchable file is written back without patches, and the reference analysis must reproduce its results."""
    d = out / "_writer_check"
    inputs = dict(task.inputs())
    for name, table in tables.items():
        target = d / "data" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        table.write(target)
        inputs[name] = target
    new = rerun(frozen / "analysis.py", inputs, d / "rerun", sandbox)
    old = json.loads((frozen / "results.json").read_text())
    check = (WriterCheck(ok=False, reason="analysis fails on rewritten inputs") if new is None else
             WriterCheck(ok=True) if same_results(old, new) else
             WriterCheck(ok=False, reason="rewritten inputs change results: " +
                         ", ".join(k for k in old if not same_results(old.get(k), new.get(k)))[:300]))
    (out / "writer_check.json").write_text(check.model_dump_json(indent=2))
    return check


def label_candidate(task: TaskSpec, frozen: Path, intervention: Intervention, out: Path,
                    sandbox: Sandbox, tables: Tables) -> GoldRevision:
    d = out / intervention.id
    d.mkdir(parents=True, exist_ok=True)
    (d / "intervention.json").write_text(intervention.model_dump_json(indent=2))
    inputs = corrected_inputs(task, intervention, d / "data", tables)
    new = rerun(frozen / "analysis.py", inputs, d / "rerun", sandbox)
    report = Report.model_validate_json((frozen / "report.json").read_text())
    old = json.loads((frozen / "results.json").read_text())
    gold = gold_revision(task.id, intervention.id, report, old, new)
    (d / "gold.json").write_text(gold.model_dump_json(indent=2))
    return gold


_worker: tuple[TaskSpec, Path, Path, Sandbox, Tables] | None = None


def _init_worker(task: TaskSpec, frozen: Path, out: Path, sandbox: Sandbox) -> None:
    global _worker
    _worker = (task, frozen, out, sandbox, load_tables(task))


def _label(intervention: Intervention) -> GoldRevision:
    assert _worker is not None
    task, frozen, out, sandbox, tables = _worker
    return label_candidate(task, frozen, intervention, out, sandbox, tables)


def run_interventions(task: TaskSpec, analysis_dir: Path, out: Path, sandbox: Sandbox,
                      workers: int = 32, seed: int = 0) -> list[str]:
    frozen = analysis_dir / "frozen"
    out.mkdir(parents=True, exist_ok=True)
    tables = load_tables(task)
    if not check_writer(task, frozen, tables, out, sandbox).ok:
        (out / "selected.json").write_text("[]")
        return []
    cands = [c for name, table in tables.items() for c in candidates(table, name, frozen / "analysis.py", seed=seed)]
    # Worker processes, not threads: writing a corrected workbook is CPU-bound Python (minutes for a 44 MB .xlsx),
    # so threads would serialise on the GIL. Each worker loads the task's tables once.
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init_worker,
                             initargs=(task, frozen, out, sandbox)) as pool:
        golds = list(pool.map(_label, cands))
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
