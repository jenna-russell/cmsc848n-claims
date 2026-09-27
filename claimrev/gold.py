"""Gold revision labels from re-running the reference analysis on corrected data."""

from __future__ import annotations

from claimrev.checks import evaluate_check, render, template_keys
from claimrev.schema import (ClaimType, GoldLabel, GoldRevision, InterventionOutcome, Report, Results,
                             RevisionLabel)


def gold_revision(task_id: str, intervention_id: str, report: Report, old: Results,
                  new: Results | None) -> GoldRevision:
    if new is None:
        return GoldRevision(task_id=task_id, intervention_id=intervention_id,
                            outcome=InterventionOutcome.BROKEN, labels=[])
    labels: dict[str, GoldLabel] = {}
    for claim in report.claims:
        old_text = render(claim.template, old)
        if claim.type == ClaimType.JUDGMENT:
            continue
        try:
            new_text: str | None = render(claim.template, new)
        except (KeyError, ValueError, TypeError):
            new_text = None
        check_old = evaluate_check(claim.check, old).passed if claim.check else None
        check_new = evaluate_check(claim.check, new).passed if claim.check else None
        if new_text is None or (claim.check and check_new is not True) or _category_changed(claim.template, old, new):
            label = RevisionLabel.REVERSE
        elif new_text != old_text:
            label = RevisionLabel.UPDATE
        else:
            label = RevisionLabel.KEEP
        labels[claim.id] = GoldLabel(claim_id=claim.id, label=label, source="auto", old_text=old_text,
                                     new_text=new_text if label != RevisionLabel.REVERSE else None,
                                     check_old=check_old, check_new=check_new)
    for claim in report.claims:
        if claim.type != ClaimType.JUDGMENT:
            continue
        support = [labels[c].label for c in claim.cites if c in labels]
        settled = support and all(s == RevisionLabel.KEEP for s in support)
        text = render(claim.template, old)
        labels[claim.id] = GoldLabel(claim_id=claim.id, label=RevisionLabel.KEEP if settled else None,
                                     source="auto" if settled else "pending", old_text=text,
                                     new_text=text if settled else None, check_old=None, check_new=None)
    auto = [l.label for l in labels.values() if l.source == "auto"]
    outcome = (InterventionOutcome.FLIP if RevisionLabel.REVERSE in auto
               else InterventionOutcome.NUMBERS_ONLY if RevisionLabel.UPDATE in auto
               else InterventionOutcome.NULL)
    return GoldRevision(task_id=task_id, intervention_id=intervention_id, outcome=outcome,
                        labels=[labels[c.id] for c in report.claims])


def _category_changed(template: str, old: Results, new: Results) -> bool:
    """A data-derived category name in the sentence changed, so the claim is now about a different group."""
    return any((isinstance(old.get(k), str) or isinstance(new.get(k), str)) and old.get(k) != new.get(k)
               for k in template_keys(template))
