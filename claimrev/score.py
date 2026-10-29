"""Claim-level scoring of a revision against gold labels."""

from __future__ import annotations

import re
from collections import Counter

from pydantic import BaseModel

from claimrev.schema import GoldRevision, RevisedReport, RevisionLabel

NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")
CHANGED = {RevisionLabel.UPDATE, RevisionLabel.REVERSE, RevisionLabel.CAVEAT}


class ClaimScore(BaseModel):
    claim_id: str
    gold: RevisionLabel
    pred: RevisionLabel | None
    label_correct: bool
    churn: bool
    """A should-keep claim was edited, but its numbers are unchanged at the report's precision."""
    correct: bool
    """Label correct and, for updates, the new numbers match the reference analysis."""
    values_correct: bool | None


class RevisionScore(BaseModel):
    claims: list[ClaimScore]
    counts: dict[str, int]
    failed: bool = False
    """The method produced no revision; the report is scored as left unchanged."""

    @property
    def should_change(self) -> list[ClaimScore]:
        return [c for c in self.claims if c.gold in (RevisionLabel.UPDATE, RevisionLabel.REVERSE)]

    @property
    def should_keep(self) -> list[ClaimScore]:
        return [c for c in self.claims if c.gold == RevisionLabel.KEEP]


def numbers_in(text: str) -> list[tuple[float, int]]:
    """(value, decimals) for every number in the text. For scientific notation the precision comes from the
    mantissa digits and the exponent: 9.11e-14 is precise to 1e-16 (decimals = 16)."""
    out = []
    for m in NUMBER.findall(text):
        s = m.replace(",", "")
        mantissa, _, exponent = s.lower().partition("e")
        decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        out.append((float(s), decimals - int(exponent) if exponent else decimals))
    return out


def numbers_match(gold_text: str, pred_text: str) -> bool:
    """Every number in the gold sentence appears in the prediction, within one unit of the gold's last digit."""
    def tol(value: float, d: int) -> float:  # decimals may differ by one rounding unit; integers must match
        return (10.0 ** -d if d > 0 else 0.5) + 1e-12 * abs(value)
    pred = [v for v, _ in numbers_in(pred_text)]
    return all(any(abs(p - g) <= tol(g, d) for p in pred) for g, d in numbers_in(gold_text))


def score(gold: GoldRevision, revised: RevisedReport | None) -> RevisionScore:
    preds = {r.claim_id: r for r in revised.revisions} if revised else {}
    claims = []
    for g in gold.labels:
        if g.source != "auto" or g.label is None:
            continue
        p = preds.get(g.claim_id)
        pred = p.label if p else (RevisionLabel.KEEP if revised is None else None)
        values = numbers_match(g.new_text, p.new_text) if (p and g.label == RevisionLabel.UPDATE and g.new_text) else None
        restated = bool(p and g.restatement and pred == RevisionLabel.UPDATE
                        and numbers_match(g.restatement, p.new_text)
                        and all(cat.lower() in p.new_text.lower() for cat in g.changed_categories))
        correct = (pred == g.label and (values is not False)) or restated
        churn = bool(p and g.label == RevisionLabel.KEEP and pred == RevisionLabel.UPDATE
                     and numbers_match(g.old_text, p.new_text))
        claims.append(ClaimScore(claim_id=g.claim_id, gold=g.label, pred=pred, label_correct=pred == g.label,
                                 churn=churn, correct=correct or churn, values_correct=values))
    return RevisionScore(claims=claims, counts=Counter(f"{c.gold}->{c.pred}" for c in claims), failed=revised is None)


class Summary(BaseModel):
    n_instances: int
    failure_rate: float
    n_claims: int
    revision_recall: float | None
    revision_precision: float | None
    """Correctly revised should-change claims over all claims the method changed (churn is not a change)."""
    revision_f1: float | None
    over_revision_rate: float | None
    churn_rate: float | None
    stale_rate: float | None
    label_accuracy: float | None
    accuracy: float | None


def summarize(scores: list[RevisionScore]) -> Summary:
    claims = [c for s in scores for c in s.claims]
    change = [c for s in scores for c in s.should_change]
    keep = [c for s in scores for c in s.should_keep]

    def frac(num: int, den: list) -> float | None:
        return num / len(den) if den else None

    fixed = sum(c.correct for c in change)
    changed = [c for c in change if c.pred in CHANGED] + [c for c in keep if c.pred in CHANGED and not c.churn]
    recall, precision = frac(fixed, change), frac(fixed, changed)
    f1 = (0.0 if not fixed else 2 * precision * recall / (precision + recall)) if change else None

    return Summary(
        n_instances=len(scores), n_claims=len(claims),
        failure_rate=sum(s.failed for s in scores) / len(scores) if scores else 0.0,
        revision_recall=recall,
        revision_precision=precision,
        revision_f1=f1,
        over_revision_rate=frac(sum(c.pred in CHANGED and not c.churn for c in keep), keep),
        churn_rate=frac(sum(c.churn for c in keep), keep),
        stale_rate=frac(sum(c.pred in (RevisionLabel.KEEP, None) for c in change), change),
        label_accuracy=frac(sum(c.label_correct for c in claims), claims),
        accuracy=frac(sum(c.correct for c in claims), claims),
    )
