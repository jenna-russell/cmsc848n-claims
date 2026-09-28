"""Core data model: claims, reports, interventions, gold labels, revisions."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field

Scalar = float | int | str | bool | None
Results = dict[str, Scalar]


class ClaimType(StrEnum):
    NUMERIC = "numeric"
    COMPARISON = "comparison"
    SIGNIFICANCE = "significance"
    RANKING = "ranking"
    FIGURE = "figure"
    JUDGMENT = "judgment"


class Claim(BaseModel):
    """One report sentence. Numbers appear as {key:fmt} placeholders over results.json."""

    id: str
    type: ClaimType
    template: str
    cites: list[str] = Field(default_factory=list)
    check: str | None = None


class Report(BaseModel):
    title: str
    claims: list[Claim]

    def claim(self, claim_id: str) -> Claim:
        return next(c for c in self.claims if c.id == claim_id)


class RevisionLabel(StrEnum):
    KEEP = "keep"
    UPDATE = "update"
    REVERSE = "reverse"
    CAVEAT = "caveat"


class RemoveRows(BaseModel):
    op: Literal["remove_rows"] = "remove_rows"
    rows: list[int]


class SetValues(BaseModel):
    op: Literal["set_values"] = "set_values"
    column: str
    rows: list[int]
    values: list[Scalar]


Patch = Annotated[RemoveRows | SetValues, Field(discriminator="op")]


class InterventionKind(StrEnum):
    REMOVE_RECORDS = "remove_records"
    CORRECT_VALUE = "correct_value"
    REPLACE_EVIDENCE = "replace_evidence"
    NULL = "null"


class FilePatch(BaseModel):
    file: str
    patch: Patch


class Intervention(BaseModel):
    """A machine-readable correction to one input file (plus optional further corrections applied in the same
    round, ``more``), and the changelog agents see."""

    id: str
    kind: InterventionKind
    file: str
    changelog: str
    patch: Patch
    generator: str
    more: list[FilePatch] = []

    def patches_by_file(self) -> dict[str, list[Patch]]:
        out: dict[str, list[Patch]] = {self.file: [self.patch]}
        for m in self.more:
            out.setdefault(m.file, []).append(m.patch)
        return out


class InterventionOutcome(StrEnum):
    NULL = "null"
    NUMBERS_ONLY = "numbers_only"
    FLIP = "flip"
    BROKEN = "broken"


class GoldLabel(BaseModel):
    claim_id: str
    label: RevisionLabel | None
    source: Literal["auto", "human", "pending"]
    old_text: str
    new_text: str | None
    check_old: bool | None
    check_new: bool | None
    restatement: str | None = None
    """For a reversal caused only by a changed category (e.g. a new top group), the correct new sentence."""
    changed_categories: list[str] = []


class GoldRevision(BaseModel):
    task_id: str
    intervention_id: str
    outcome: InterventionOutcome
    labels: list[GoldLabel]


class ClaimRevision(BaseModel):
    claim_id: str
    label: RevisionLabel
    new_text: str
    rationale: str = ""


class RevisedReport(BaseModel):
    revisions: list[ClaimRevision]
