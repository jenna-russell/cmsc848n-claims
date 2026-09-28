"""RQ5: multi-round corrections.

Built per task from the task's labelled candidate corrections:
  chain      three commuting corrections from different generator families, applied one per round
  reordered  the same three in reverse order (the final data are identical, so final reports should agree)
  roundtrip  a conclusion-flipping correction, then its revert (the final data equal the original)

Each round's gold comes from re-running the frozen reference analysis on that round's data. A method revises
its own previous output in every round.

Layout under ``<run>/<task>/rounds/<chain>/``: chain.json, step<k>/data, step<k>/rerun, step<k>/gold.json,
<method>/step<k>/record.json
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from claimrev.checks import render
from claimrev.gold import gold_revision
from claimrev.sandbox import Sandbox, remove_tree
from claimrev.schema import GoldRevision, Intervention, InterventionOutcome, Patch, Report, SetValues
from claimrev.stages.analyze import rerun
from claimrev.stages.revise import RevisionContext, RevisionRecord, revise
from claimrev.tables import TextTable
from claimrev.tasks import TaskSpec

REVERT = "revert:"


class Chain(BaseModel):
    id: str
    kind: Literal["chain", "reordered", "roundtrip"]
    steps: list[str]
    """Intervention ids applied at each round; ``revert:<id>`` undoes that correction."""


def _family(iid: str) -> str:
    return iid.split("-")[0].split("_")[0]


def _commute(a: Intervention, b: Intervention) -> bool:
    if a.file != b.file:
        return True
    pa, pb = a.patch, b.patch
    if isinstance(pa, SetValues) and isinstance(pb, SetValues) and pa.column == pb.column:
        return not set(pa.rows) & set(pb.rows)
    return True


def build_chains(task: TaskSpec, idir: Path) -> list[Chain]:
    """Pick one chain (flip + numbers-only + one more, distinct families, pairwise commuting) and one round trip."""
    outcomes = json.loads((idir / "summary.json").read_text())
    ivs = {i: Intervention.model_validate_json((idir / i / "intervention.json").read_text())
           for i in sorted(outcomes) if outcomes[i] != InterventionOutcome.BROKEN}
    by = {o: [i for i in ivs if outcomes[i] == o] for o in ("flip", "numbers_only", "null")}
    chosen: list[str] = []
    for pool in (by["flip"], by["numbers_only"], by["numbers_only"] + by["flip"]):
        for i in pool:
            if i not in chosen and _family(i) not in {_family(c) for c in chosen} \
                    and all(_commute(ivs[i], ivs[c]) for c in chosen):
                chosen.append(i)
                break
    chains = []
    if len(chosen) == 3:
        chains += [Chain(id="chain", kind="chain", steps=chosen),
                   Chain(id="reordered", kind="reordered", steps=list(reversed(chosen)))]
    if by["flip"]:
        chains.append(Chain(id="roundtrip", kind="roundtrip", steps=[by["flip"][0], REVERT + by["flip"][0]]))
    return chains


def _applied(steps: list[str], k: int) -> list[str]:
    """Corrections in force after round k."""
    active: list[str] = []
    for s in steps[:k]:
        if s.startswith(REVERT):
            active.remove(s[len(REVERT):])
        else:
            active.append(s)
    return active


def _changelog(step: str, ivs: dict[str, Intervention]) -> str:
    if step.startswith(REVERT):
        return (f"The previous correction ({ivs[step[len(REVERT):]].changelog.rstrip('.')}) was itself a mistake "
                "and has been reverted; the affected file is back to its earlier state.")
    return ivs[step].changelog


def prepare(task: TaskSpec, frozen: Path, idir: Path, chain: Chain, out: Path, sandbox: Sandbox) -> list[GoldRevision]:
    """Materialize each round's data, re-run the reference analysis, and write per-round gold."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "chain.json").write_text(chain.model_dump_json(indent=2))
    ivs = {s.removeprefix(REVERT): Intervention.model_validate_json(
        (idir / s.removeprefix(REVERT) / "intervention.json").read_text()) for s in chain.steps}
    report = Report.model_validate_json((frozen / "report.json").read_text())
    prev = json.loads((frozen / "results.json").read_text())
    golds = []
    for k in range(1, len(chain.steps) + 1):
        d = out / f"step{k}"
        remove_tree(d / "data")
        (d / "data").mkdir(parents=True)
        patches: dict[str, list[Patch]] = {}
        for iid in _applied(chain.steps, k):
            patches.setdefault(ivs[iid].file, []).append(ivs[iid].patch)
        for f in task.data_files():
            if f.name in patches:
                TextTable.load(f, task.patch_file(f.name)).apply_all(patches[f.name]).write(d / "data" / f.name)
            else:
                shutil.copy2(f, d / "data" / f.name)
        new = rerun(frozen / "analysis.py", sorted((d / "data").iterdir()), d / "rerun", sandbox)
        gold = gold_revision(task.id, f"{chain.id}/step{k}", report, prev, new)
        (d / "gold.json").write_text(gold.model_dump_json(indent=2))
        (d / "changelog.txt").write_text(_changelog(chain.steps[k - 1], ivs))
        golds.append(gold)
        prev = new if new is not None else prev
    return golds


def run_chain(task: TaskSpec, frozen: Path, chain_dir: Path, method: str, method_dir: str, seed: int = 0
              ) -> list[RevisionRecord]:
    """Revise round after round; each round starts from the method's own previous report."""
    chain = Chain.model_validate_json((chain_dir / "chain.json").read_text())
    report = Report.model_validate_json((frozen / "report.json").read_text())
    results = json.loads((frozen / "results.json").read_text())
    texts = {c.id: render(c.template, results) for c in report.claims}
    inputs = task.data_files()
    records = []
    for k in range(1, len(chain.steps) + 1):
        d = chain_dir / f"step{k}"
        new_results = json.loads((d / "rerun" / "results.json").read_text()) if (d / "rerun" / "results.json").exists() else results
        ctx = RevisionContext(task=task, intervention_id=f"{chain.id}/step{k}", title=report.title, texts=texts,
                              changelog=(d / "changelog.txt").read_text(), original_inputs=inputs,
                              corrected_inputs=sorted((d / "data").iterdir()), analysis_py=frozen / "analysis.py",
                              original_results=results)
        rec = revise(ctx, method, chain_dir / method_dir / f"step{k}", seed)
        records.append(rec)
        if rec.revised is not None:
            texts = {**texts, **{r.claim_id: r.new_text for r in rec.revised.revisions if r.claim_id in texts}}
        inputs, results = sorted((d / "data").iterdir()), new_results
    return records

