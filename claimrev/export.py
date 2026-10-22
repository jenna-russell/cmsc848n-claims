"""Export a run's reference suite into the repo (small, versioned) plus a claim review sheet.

suite/<run>/<task>/            analysis.py, results.json, report.json, record.json
suite/<run>/<task>/<id>/       intervention.json, gold.json for each selected correction
suite/<run>/claims_review.csv  one row per claim for human verification of the gold standard
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from claimrev.checks import check_keys, render, template_keys
from claimrev.schema import Report
from claimrev.tasks import TaskSpec

REVIEW_COLUMNS = ["task", "claim_id", "type", "sentence", "check", "cited_values",
                  "faithful (y/n)", "check_ok (y/n)", "substantive (y/n)", "notes"]


def export_suite(run_dir: Path, tasks: list[TaskSpec], dest: Path) -> int:
    rows: list[dict[str, str]] = []
    for task in tasks:
        base = run_dir / task.id
        frozen = base / "analysis" / "frozen"
        if not (frozen / "report.json").exists():
            continue
        out = dest / task.id
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        for name in ("analysis.py", "results.json", "report.json"):
            shutil.copy2(frozen / name, out / name)
        shutil.copy2(base / "analysis" / "record.json", out / "record.json")
        selected = base / "interventions" / "selected.json"
        for iid in json.loads(selected.read_text()) if selected.exists() else []:
            (out / iid).mkdir()
            for name in ("intervention.json", "gold.json"):
                shutil.copy2(base / "interventions" / iid / name, out / iid / name)
        rows += _review_rows(task.id, frozen)
    with (dest / "claims_review.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _review_rows(task_id: str, frozen: Path) -> list[dict[str, str]]:
    report = Report.model_validate_json((frozen / "report.json").read_text())
    results = json.loads((frozen / "results.json").read_text())
    rows = []
    for c in report.claims:
        keys = template_keys(c.template) | (check_keys(c.check) if c.check else set())
        rows.append({"task": task_id, "claim_id": c.id, "type": c.type.value,
                     "sentence": render(c.template, results), "check": c.check or "",
                     "cited_values": "; ".join(f"{k}={results.get(k)!r}" for k in sorted(keys))})
    return rows
