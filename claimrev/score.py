"""Claim-level scoring of a revision against gold labels."""

from __future__ import annotations

import re
from collections import Counter

from pydantic import BaseModel

from claimrev.schema import GoldRevision, RevisedReport, RevisionLabel

NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
CHANGED = {RevisionLabel.UPDATE, RevisionLabel.REVERSE, RevisionLabel.CAVEAT}


class ClaimScore(BaseModel):
    claim_id: str
    gold: RevisionLabel
    pred: RevisionLabel | None
    correct: bool
    values_correct: bool | None


class RevisionScore(BaseModel):
    claims: list[ClaimScore]
    counts: dict[str, int]

    @property
    def should_change(self) -> list[ClaimScore]:
        return [c for c in self.claims if c.gold in (RevisionLabel.UPDATE, RevisionLabel.REVERSE)]

    @property
    def should_keep(self) -> list[ClaimScore]:
        return [c for c in self.claims if c.gold == RevisionLabel.KEEP]


def _numbers(text: str) -> list[tuple[float, int]]:
    """(value, decimals) for every number in the text."""
    out = []
    for m in NUMBER.findall(text):
        s = m.replace(",", "")
        out.append((float(s), len(s.split(".")[1]) if "." in s else 0))
    return out


def numbers_match(gold_text: str, pred_text: str) -> bool:
    """Every number in the gold sentence appears in the prediction, up to the gold's rounding."""
    pred = [v for v, _ in _numbers(pred_text)]
    return all(any(abs(p - g) <= 0.5 * 10 ** -d + 1e-9 for p in pred) for g, d in _numbers(gold_text))


def score(gold: GoldRevision, revised: RevisedReport | None) -> RevisionScore:
    preds = {r.claim_id: r for r in revised.revisions} if revised else {}
    claims = []
    for g in gold.labels:
        if g.source != "auto" or g.label is None:
            continue
        p = preds.get(g.claim_id)
        pred = p.label if p else None
        values = numbers_match(g.new_text, p.new_text) if (p and g.label == RevisionLabel.UPDATE and g.new_text) else None
        correct = pred == g.label and (values is not False)
        claims.append(ClaimScore(claim_id=g.claim_id, gold=g.label, pred=pred, correct=correct, values_correct=values))
    return RevisionScore(claims=claims, counts=Counter(f"{c.gold}->{c.pred}" for c in claims))


class Summary(BaseModel):
    n_instances: int
    n_claims: int
    revision_recall: float | None
    over_revision_rate: float | None
    stale_rate: float | None
    accuracy: float | None


def summarize(scores: list[RevisionScore]) -> Summary:
    claims = [c for s in scores for c in s.claims]
    change = [c for s in scores for c in s.should_change]
    keep = [c for s in scores for c in s.should_keep]

    def frac(num: int, den: list) -> float | None:
        return num / len(den) if den else None

    return Summary(
        n_instances=len(scores), n_claims=len(claims),
        revision_recall=frac(sum(c.correct for c in change), change),
        over_revision_rate=frac(sum(c.pred in CHANGED for c in keep), keep),
        stale_rate=frac(sum(c.pred in (RevisionLabel.KEEP, None) for c in change), change),
        accuracy=frac(sum(c.correct for c in claims), claims),
    )
