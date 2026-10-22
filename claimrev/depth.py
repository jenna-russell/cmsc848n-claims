"""RQ4: dependency depth of each claim (first pass: LLM-annotated from the analysis code, human-verifiable).

Depth counts computation stages between the raw input columns and the value a claim reports:
  1  computed directly from raw input columns (filtering or dropping missing rows allowed): counts, group means,
     shares, correlations of raw columns, tests on raw columns
  2  computed from a derived table or derived variables: recoded, imputed, standardized, merged or aggregated
     data, or tests on such data
  3  computed from a fitted model or its outputs: clusters, predictions, components, importances, CV scores
  4  model outputs processed further (e.g. statistics over cluster profiles)
  judgment claims: 1 + the maximum depth of the claims they cite
Every label carries a short lineage path so a person can check it.
"""

from __future__ import annotations

import json
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

from claimrev.agents import parse_endpoint
from claimrev.checks import check_keys, template_keys
from claimrev.schema import ClaimType, Report

PROMPT = """You are auditing a data analysis. Below are the analysis script and the report's claims. Each claim is a
sentence template whose placeholders are keys of the script's results.json, plus the keys its check uses.

For every NON-judgment claim, trace each cited key back through the script to the raw input columns and assign
a dependency depth:
  1 = computed directly from raw input columns (filtering or dropping missing rows is allowed): counts, group
      means, shares, correlations or tests on raw columns
  2 = computed from a derived table or derived variables: recoded, imputed, standardized, merged or aggregated
      data, or tests on such data
  3 = computed from a fitted model or its outputs: clusters, predictions, components, importances, CV scores
  4 = model outputs processed further
Use the deepest cited key. Give a short lineage path, e.g. "raw chol, target -> groupby mean".

## Script

```python
{code}
```

## Claims

{claims}

Reply with JSON: {{"labels": [{{"claim_id": "C1", "depth": 1, "path": "..."}}]}} covering every non-judgment claim."""


class DepthLabel(BaseModel):
    claim_id: str
    depth: int
    path: str = ""


class DepthLabels(BaseModel):
    labels: list[DepthLabel]


def label_depths(frozen: Path, endpoint: str) -> DepthLabels:
    report = Report.model_validate_json((frozen / "report.json").read_text())
    claims = "\n".join(
        f"- {c.id} [{c.type.value}]: {c.template}  (keys: {sorted(template_keys(c.template) | (check_keys(c.check) if c.check else set()))})"
        for c in report.claims if c.type != ClaimType.JUDGMENT)
    ep = parse_endpoint(endpoint)
    client = OpenAI(base_url=ep.url, api_key="local", timeout=1800)
    resp = client.chat.completions.create(
        model=ep.model, temperature=1.0, max_tokens=32768, extra_body=ep.extra_body,
        messages=[{"role": "user", "content": PROMPT.format(code=(frozen / "analysis.py").read_text(), claims=claims)}],
        response_format={"type": "json_schema", "json_schema": {"name": "depths", "schema": DepthLabels.model_json_schema()}})
    labels = DepthLabels.model_validate_json(resp.choices[0].message.content or "")
    depth = {l.claim_id: l for l in labels.labels}
    for c in report.claims:  # judgment claims: one more than the deepest claim they cite
        if c.type == ClaimType.JUDGMENT:
            cited = [depth[x].depth for x in c.cites if x in depth]
            depth[c.id] = DepthLabel(claim_id=c.id, depth=1 + max(cited, default=1), path=f"judgment over {c.cites}")
    return DepthLabels(labels=[depth[c.id] for c in report.claims if c.id in depth])


def load_depths(frozen: Path) -> dict[str, int]:
    path = frozen.parent / "depth.json"
    if not path.exists():
        return {}
    return {l.claim_id: l.depth for l in DepthLabels.model_validate_json(path.read_text()).labels}


def save_depths(frozen: Path, labels: DepthLabels) -> None:
    (frozen.parent / "depth.json").write_text(json.dumps(labels.model_dump(), indent=2))
