"""Scoring for multi-round corrections (RQ5).

State accuracy after round k judges each claim's CURRENT TEXT against the reference analysis re-run on round
k's data. Labels are not used: they are relative to the previous round's report, not to the data.
  conclusion still holds  -> numbers and data-derived category names match the re-rendered sentence
  conclusion fails        -> withdrawn (no numbers left), or restated: numbers match the re-rendered sentence
                             and the wording differs from it (so the old conclusion with new numbers fails)
"""

from __future__ import annotations

import json
from pathlib import Path

import re

from pydantic import BaseModel

from claimrev.checks import evaluate_check, render, template_keys
from claimrev.schema import Claim, ClaimType, Report, Results, RevisionLabel
from claimrev.score import NUMBER, numbers_in, numbers_match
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


def _skeleton(text: str) -> str:
    """Wording with numbers and punctuation removed."""
    return " ".join(re.sub(r"[^a-z]+", " ", NUMBER.sub(" ", text.lower())).split())


def state_correct(claim: Claim, results: Results | None, text: str) -> bool:
    try:
        expected = render(claim.template, results or {})
    except (KeyError, ValueError, IndexError, TypeError):
        return not numbers_in(text)  # the claim's outputs no longer exist: only a withdrawal is right
    categories = [str(results[k]) for k in template_keys(claim.template) if isinstance((results or {}).get(k), str)]
    names_ok = all(c.lower() in text.lower() for c in categories)
    holds = claim.check is None or evaluate_check(claim.check, results or {}).passed is True
    if holds:
        return names_ok and numbers_match(expected, text)
    withdrawn = not numbers_in(text)
    restated = names_ok and numbers_match(expected, text) and _skeleton(text) != _skeleton(expected)
    return withdrawn or restated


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
    claims = [c for c in report.claims if c.type != ClaimType.JUDGMENT]
    for k, state in enumerate(states, start=1):
        path = chain_dir / f"step{k}" / "rerun" / "results.json"
        new = json.loads(path.read_text()) if path.exists() else None
        scored = [state_correct(c, new, state[c.id].text) for c in claims]
        accuracy.append(sum(scored) / len(scored) if scored else 0.0)
    return ChainScore(chain_id=chain.id, kind=chain.kind, state_accuracy=accuracy, final_states=states[-1],
                      failures=sum(r.revised is None for r in recs))


def order_disagreement(a: dict[str, ClaimState], b: dict[str, ClaimState], claims: list[Claim],
                       final: Results | None) -> float:
    """Share of claims on which two final reports (same final data, different correction order) disagree: their
    numbers differ, or one is correct for the final data and the other is not. Paraphrase alone is not a
    disagreement."""
    differ = []
    for c in claims:
        ta, tb = a[c.id].text, b[c.id].text
        same_numbers = numbers_match(ta, tb) and numbers_match(tb, ta)
        differ.append(not same_numbers or state_correct(c, final, ta) != state_correct(c, final, tb))
    return sum(differ) / len(differ) if differ else 0.0
