# Revise a data-analysis report after a data correction

An earlier analysis produced the report below. One of its input files has since been corrected.
Decide, for every claim, whether it must change, and write the revised report.

## Original report

{report}

## Data correction

{changelog}

{method_section}

## Output (required)

Write `revised_report.json` in the current directory, with one entry per original claim id:

```json
{{"revisions": [
  {{"claim_id": "C1", "label": "update",
    "new_text": "Patients with heart disease have higher mean cholesterol (249.8 mg/dl) than patients without (243.0 mg/dl).",
    "rationale": "Mean cholesterol shifts after the duplicate rows are removed; the direction is unchanged."}}
]}}
```

- `label` is one of:
  - `keep`: the sentence is still exactly right and needs no edit.
  - `update`: the conclusion still holds but a number or name in the sentence changes.
  - `reverse`: the conclusion no longer holds, so the sentence must be withdrawn or restated
    with the opposite or null finding.
  - `caveat`: the sentence stays but needs a qualification.
- `new_text` is the full revised sentence. For `keep`, repeat the original sentence unchanged.
- `rationale` says which part of the correction forced the change, or why nothing changed.
- Change only what the correction actually affects. Unnecessary edits count as errors.
