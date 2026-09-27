"""Stability screen: drop claims that flip under harmless random subsampling.

A claim such as "the best cross-validation fold was fold 7" reverses under almost any
change to the data. Such claims would make every correction look conclusion-flipping,
so before a report is frozen we re-run the analysis on a few random 5% subsamples and
drop any claim that reverses.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from claimrev.gold import gold_revision
from claimrev.sandbox import Sandbox
from claimrev.schema import RemoveRows, Report, Results, RevisionLabel
from claimrev.tables import TextTable
from claimrev.tasks import TaskSpec


def fragile_claims(task: TaskSpec, report: Report, analysis_py: Path, results: Results, sandbox: Sandbox,
                   scratch: Path, n: int = 3, frac: float = 0.05) -> dict[str, str]:
    from claimrev.stages.analyze import rerun  # local import: analyze imports this module

    reasons: dict[str, str] = {}
    for seed in range(n):
        dest = scratch / f"subsample{seed}"
        inputs = _subsample(task, dest / "data", frac, seed)
        new = rerun(analysis_py, inputs, dest / "rerun", sandbox)
        if new is None:
            continue
        for label in gold_revision(task.id, f"subsample{seed}", report, results, new).labels:
            if label.label == RevisionLabel.REVERSE and label.claim_id not in reasons:
                reasons[label.claim_id] = f"fragile: reverses when {frac:.0%} of rows are randomly dropped (seed {seed})"
    return reasons


def _subsample(task: TaskSpec, dest: Path, frac: float, seed: int) -> list[Path]:
    rng = np.random.default_rng(1000 + seed)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for f in task.data_files():
        target = dest / f.name
        spec = next((p for p in task.patch_files if p.name == f.name), None)
        if spec is None:
            shutil.copy2(f, target)
        else:
            table = TextTable.load(f, spec)
            rows = sorted(rng.choice(len(table.rows), size=int(frac * len(table.rows)), replace=False).tolist())
            table.apply(RemoveRows(rows=rows)).write(target)
        out.append(target)
    return out
