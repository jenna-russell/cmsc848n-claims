"""RQ2: dependency-graph revision (and its RQ3 ablations).

The method sees what the tool-using baseline sees (report, analysis.py, results.json, original and corrected
inputs) and never the gold claim records. It builds its own claim graph:

  1. link     one LLM call turns every report sentence into a template over results.json keys plus an executable
              check (same schema as the analysis contract), helped by deterministic value-match hints
  2. verify   a linked claim must re-render the original sentence's numbers and pass its check on the original
              results; otherwise it is unverified
  3. rerun    the analysis script is re-executed on the corrected inputs
  4. decide   verified claims are labelled by code: check fails or a category changes -> reverse;
              rendered sentence changes -> update (new sentence rendered from the template); else keep
  5. rewrite  one LLM call handles only reversed, unverified, and affected judgment claims

Variants (RQ3): "shuffle" permutes link sets across claims before deciding; "nocheck" lets the LLM decide
every claim whose linked values changed; "reexec" gives the LLM the full old/new outputs with no links.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from claimrev.agents import Usage, parse_endpoint
from claimrev.checks import CheckSyntaxError, check_keys, evaluate_check, render, template_keys
from claimrev.sandbox import Sandbox
from claimrev.schema import Claim, ClaimRevision, ClaimType, Results, RevisedReport, RevisionLabel
from claimrev.score import numbers_in, numbers_match

Variant = Literal["full", "shuffle", "nocheck", "reexec"]

LINK_PROMPT = """You are given a data-analysis script, its outputs (results.json), and the report written from them.
Turn every report sentence into a claim record:
- "template": the sentence with every number and data-derived category name replaced by a placeholder
  {{key}} or {{key:format}} over results.json keys, so that str.format(**results) reproduces the sentence
  (choose formats such as :.1f, :.3f, :.1% that reproduce the printed numbers)
- "type": numeric, comparison, significance, ranking, figure, or judgment
- "cites": the results.json keys used (for judgment claims: the ids of the claims it rests on)
- "check": a Python boolean expression over r (results.json) that is true exactly when the sentence's
  qualitative content holds (direction, significance level, which group ranks first, a threshold); null for
  purely descriptive numbers and for judgment claims
Keep "id" equal to the sentence's claim id.

## Script
```python
{code}
```

## results.json
```json
{results}
```

## Report sentences, with results.json keys whose values match each number (hints, may be incomplete)
{sentences}

Reply with JSON: {{"claims": [{{"id": "C1", "type": "...", "template": "...", "cites": [...], "check": "..."}}]}}"""

REWRITE_PROMPT = """A data-analysis report is being revised after a correction to its input data.

Correction: {changelog}

For each claim below you get the original sentence, the analysis outputs it depends on (value before -> after
the correction), and why it needs attention. Decide a label (update, reverse, caveat, or keep) and write the
revised sentence. "reverse" means the claim's conclusion no longer holds: restate it with the correct finding
or withdraw it. Change nothing that the new values do not require.

{items}

Reply with JSON: {{"revisions": [{{"claim_id": "C1", "label": "...", "new_text": "...", "rationale": "..."}}]}}"""

REEXEC_PROMPT = """A data-analysis report is being revised after a correction to its input data.

Correction: {changelog}

The analysis script was re-run on the corrected data. Its outputs before and after the correction:

{diff}

Report:
{report}

For every claim, decide a label (keep, update, reverse, caveat) and write the revised sentence. Change nothing
that the new outputs do not require. Reply with JSON: {{"revisions": [{{"claim_id": "C1", "label": "...",
"new_text": "...", "rationale": "..."}}]}}"""


class LinkedClaims(BaseModel):
    claims: list[Claim]


@dataclass
class _Llm:
    spec: str
    seed: int
    usage: Usage

    def json_call(self, prompt: str, schema: type[BaseModel]) -> BaseModel:
        ep = parse_endpoint(self.spec)
        client = OpenAI(base_url=ep.url, api_key="local", timeout=1800)
        start = time.monotonic()
        resp = client.chat.completions.create(
            model=ep.model, messages=[{"role": "user", "content": prompt}], temperature=1.0, seed=self.seed,
            max_tokens=32768, extra_body=ep.extra_body,
            response_format={"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}})
        self.usage = self.usage + Usage(input_tokens=resp.usage.prompt_tokens, output_tokens=resp.usage.completion_tokens,
                                        turns=1, seconds=time.monotonic() - start)
        return schema.model_validate_json(resp.choices[0].message.content or "")


def _hints(sentence: str, results: Results) -> list[str]:
    nums = numbers_in(sentence)
    hits = []
    for k, v in results.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if any(abs(c - n) <= 0.5 * 10.0 ** -d + 1e-12 * abs(n) for c in (float(v), float(v) * 100) for n, d in nums):
                hits.append(k)
        elif isinstance(v, str) and v and v.lower() in sentence.lower():
            hits.append(k)
    return hits[:8]


def _verified(claim: Claim, sentence: str, results: Results) -> bool:
    try:
        rendered = render(claim.template, results)
    except (KeyError, ValueError, IndexError, TypeError):
        return False
    if not numbers_match(sentence, rendered):
        return False
    return claim.check is None or evaluate_check(claim.check, results).passed is True


def _keys(claim: Claim) -> set[str]:
    """Result keys a claim depends on; a check outside the safe grammar contributes none (the claim then fails
    verification, since evaluate_check cannot pass it)."""
    keys = template_keys(claim.template)
    if claim.check:
        try:
            keys |= check_keys(claim.check)
        except (CheckSyntaxError, SyntaxError):
            pass
    return keys


def revise_with_graph(texts: dict[str, str], changelog: str, analysis_py: Path, original: Results,
                      corrected_inputs: dict[str, Path], out: Path, spec: str, seed: int, variant: Variant,
                      rerun_fn) -> tuple[RevisedReport, Usage, dict]:
    """Returns the revision, token usage, and a diagnostics dict (links, verification, decisions)."""
    llm = _Llm(spec, seed, Usage())
    new = rerun_fn(analysis_py, corrected_inputs, out / "rerun", Sandbox())
    new = new if new is not None else {}
    if variant == "reexec":
        diff = "\n".join(f"- {k}: {original.get(k)!r} -> {new.get(k)!r}" for k in sorted(set(original) | set(new)))
        report = "\n".join(f"- {cid}: {t}" for cid, t in texts.items())
        revised = llm.json_call(REEXEC_PROMPT.format(changelog=changelog, diff=diff, report=report), RevisedReport)
        return revised, llm.usage, {"variant": variant}

    sentences = "\n".join(f"- {cid}: {t}\n    hints: {_hints(t, original)}" for cid, t in texts.items())
    linked = llm.json_call(LINK_PROMPT.format(code=analysis_py.read_text(), results=json.dumps(original, indent=1),
                                              sentences=sentences), LinkedClaims)
    links = {c.id: c for c in linked.claims if c.id in texts}
    verified = {cid for cid, c in links.items() if c.type != ClaimType.JUDGMENT and _verified(c, texts[cid], original)}
    if variant == "shuffle":  # RQ3: same link sets, randomly reassigned among verified claims
        ids = sorted(verified)
        perm = ids[:]
        random.Random(seed).shuffle(perm)
        links = {**links, **{a: links[b].model_copy(update={"id": a}) for a, b in zip(ids, perm)}}

    revised, attention = decide_and_rewrite(texts, links, verified, original, new, changelog, llm, variant)
    diag = {"variant": variant, "linked": len(links), "verified": sorted(verified), "attention": attention,
            "links": {cid: c.model_dump() for cid, c in links.items()}}
    return revised, llm.usage, diag


def decide_and_rewrite(texts: dict[str, str], links: dict[str, Claim], verified: set[str], original: Results,
                       new: Results, changelog: str, llm: _Llm, variant: Variant = "full"
                       ) -> tuple[RevisedReport, dict[str, str]]:
    """Steps 4-5: label verified claims by their checks and re-rendered templates; send the rest to one LLM call."""
    decisions: dict[str, ClaimRevision] = {}
    attention: dict[str, str] = {}
    for cid, text in texts.items():
        c = links.get(cid)
        if cid not in verified or c is None:
            continue
        changed = any(original.get(k) != new.get(k) for k in _keys(c))
        if variant == "nocheck":
            if changed:
                attention[cid] = "linked values changed"
            else:
                decisions[cid] = ClaimRevision(claim_id=cid, label=RevisionLabel.KEEP, new_text=text, rationale="linked values unchanged")
            continue
        try:
            rendered = render(c.template, new)
        except (KeyError, ValueError, IndexError, TypeError):
            attention[cid] = "a linked output disappeared after the correction"
            continue
        category_changed = any(isinstance(original.get(k), str) and original.get(k) != new.get(k) for k in template_keys(c.template))
        if c.check and evaluate_check(c.check, new).passed is not True:
            attention[cid] = f"its check `{c.check}` no longer holds"
        elif category_changed:
            attention[cid] = "the group or category it names changed"
        elif not numbers_match(text, rendered) or not numbers_match(rendered, text):
            decisions[cid] = ClaimRevision(claim_id=cid, label=RevisionLabel.UPDATE, new_text=rendered,
                                           rationale="re-rendered from re-executed outputs; qualitative check still holds")
        else:
            decisions[cid] = ClaimRevision(claim_id=cid, label=RevisionLabel.KEEP, new_text=text, rationale="linked outputs unchanged at reported precision")

    for cid in texts:  # unverified claims, and judgment claims whose supporting claims changed
        if cid in decisions or cid in attention:
            continue
        c = links.get(cid)
        if c is not None and c.type == ClaimType.JUDGMENT:
            support = [decisions.get(x) for x in c.cites]
            if all(d is not None and d.label == RevisionLabel.KEEP for d in support):
                decisions[cid] = ClaimRevision(claim_id=cid, label=RevisionLabel.KEEP, new_text=texts[cid], rationale="supporting claims unchanged")
            else:
                attention[cid] = f"it rests on {c.cites}, which changed"
        else:
            attention[cid] = "no verified link to the analysis outputs"

    if attention:
        items = []
        for cid, why in attention.items():
            keys = sorted(_keys(links[cid])) if cid in links else _hints(texts[cid], original)
            vals = "; ".join(f"{k}: {original.get(k)!r} -> {new.get(k)!r}" for k in keys) or "(none linked)"
            items.append(f"- {cid}: {texts[cid]}\n    outputs: {vals}\n    needs attention because {why}")
        try:
            rewritten = llm.json_call(REWRITE_PROMPT.format(changelog=changelog, items="\n".join(items)), RevisedReport)
            for r in rewritten.revisions:
                if r.claim_id in attention:
                    decisions[r.claim_id] = r
        except (ValidationError, json.JSONDecodeError):
            pass
    revisions = [decisions.get(cid, ClaimRevision(claim_id=cid, label=RevisionLabel.KEEP, new_text=t, rationale="no decision"))
                 for cid, t in texts.items()]
    return RevisedReport(revisions=revisions), attention
