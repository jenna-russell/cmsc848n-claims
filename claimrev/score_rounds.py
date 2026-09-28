"""Scoring for multi-round corrections (RQ5).

State accuracy after round k: each claim of the method's current report is compared with the reference
analysis re-run on round k's data, relative to the ORIGINAL report (gold_revision(original -> round k)):
  keep/update  -> the claim must still be asserted and its numbers must match the re-rendered sentence
  reverse      -> the claim must have been withdrawn (last non-keep label was 'reverse'), or correctly restated
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from claimrev.checks import render
from claimrev.gold import gold_revision
from claimrev.schema import GoldLabel, Report, RevisionLabel
from claimrev.score import numbers_match
from claimrev.stages.revise import RevisionRecord
from claimrev.stages.rounds import Chain


class ClaimState(BaseModel):
    text: str
    withdrawn: bool = False


class ChainScore(BaseModel):
    chain_id: str
    kind: str
    state_accuracy: list[float]
    """After each round, the share of executable claims whose state is correct."""
    final_states: dict[str, ClaimState]
    failures: int


def _states(report: Report, results: dict, records: list[RevisionRecord]) -> list[dict[str, ClaimState]]:
    state = {c.id: ClaimState(text=render(c.template, results)) for c in report.claims}
    out = []
    for rec in records:
        if rec.revised is not None:
            for r in rec.revised.revisions:
                if r.claim_id in state and r.label != RevisionLabel.KEEP:
                    state[r.claim_id] = ClaimState(text=r.new_text, withdrawn=r.label == RevisionLabel.REVERSE)
        out.append({k: v.model_copy() for k, v in state.items()})
    return out


def state_correct(g: GoldLabel, s: ClaimState) -> bool:
    if g.label in (RevisionLabel.KEEP, RevisionLabel.UPDATE):
        return not s.withdrawn and numbers_match(g.new_text or g.old_text, s.text)
    restated = bool(g.restatement and numbers_match(g.restatement, s.text)
                    and all(c.lower() in s.text.lower() for c in g.changed_categories))
    return s.withdrawn or restated


def score_chain(frozen: Path, chain_dir: Path, method_dir: str) -> ChainScore | None:
    chain = Chain.model_validate_json((chain_dir / "chain.json").read_text())
    report = Report.model_validate_json((frozen / "report.json").read_text())
    original = json.loads((frozen / "results.json").read_text())
    recs = []
    for k in range(1, len(chain.steps) + 1):
        path = chain_dir / method_dir / f"step{k}" / "record.json"
        if not path.exists():
            return None
        recs.append(RevisionRecord.model_validate_json(path.read_text()))
    states = _states(report, original, recs)
    accuracy = []
    for k, state in enumerate(states, start=1):
        path = chain_dir / f"step{k}" / "rerun" / "results.json"
        new = json.loads(path.read_text()) if path.exists() else None
        gold = gold_revision("", "", report, original, new)
        scored = [state_correct(g, state[g.claim_id]) for g in gold.labels if g.source == "auto" and g.label]
        accuracy.append(sum(scored) / len(scored) if scored else 0.0)
    return ChainScore(chain_id=chain.id, kind=chain.kind, state_accuracy=accuracy, final_states=states[-1],
                      failures=sum(r.revised is None for r in recs))


def order_disagreement(a: dict[str, ClaimState], b: dict[str, ClaimState]) -> float:
    """Share of claims on which two final reports (same final data, different correction order) disagree."""
    ids = sorted(set(a) & set(b))
    differ = [a[i].withdrawn != b[i].withdrawn
              or not (numbers_match(a[i].text, b[i].text) and numbers_match(b[i].text, a[i].text)) for i in ids]
    return sum(differ) / len(ids) if ids else 0.0
