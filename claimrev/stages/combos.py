"""Several corrections in one round.

Builds a new run whose interventions each combine 2-3 corrections (different generator families, pairwise
commuting) taken from an existing run's labelled candidates. The analyses are shared with the source run
(symlinked); every combination is labelled by re-running the frozen reference analysis on the combined data.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from pathlib import Path

from claimrev.sandbox import Sandbox
from claimrev.schema import FilePatch, Intervention, InterventionOutcome
from claimrev.stages.intervene import label_candidate, select
from claimrev.stages.rounds import _commute, _family
from claimrev.tasks import TaskSpec

QUOTA = {InterventionOutcome.NUMBERS_ONLY: 2, InterventionOutcome.FLIP: 4}


def _combine(parts: list[Intervention]) -> Intervention:
    key = hashlib.sha1("|".join(p.id for p in parts).encode()).hexdigest()[:8]
    changelog = "Several corrections were made to the data: " + "; ".join(
        f"({i}) {p.changelog.rstrip('.')}" for i, p in enumerate(parts, start=1)) + "."
    first, rest = parts[0], parts[1:]
    return Intervention(id=f"multi{len(parts)}-{key}", kind=first.kind, file=first.file, changelog=changelog,
                        patch=first.patch, generator="multi", more=[FilePatch(file=p.file, patch=p.patch) for p in rest])


def build_combo_suite(task: TaskSpec, src_run: Path, dst_run: Path, sandbox: Sandbox, candidates: int = 24,
                      seed: int = 0) -> list[str]:
    src, dst = src_run / task.id, dst_run / task.id
    idir = src / "interventions"
    if not (idir / "summary.json").exists():
        return []
    dst.mkdir(parents=True, exist_ok=True)
    if not (dst / "analysis").exists():
        (dst / "analysis").symlink_to((src / "analysis").resolve())
    outcomes = json.loads((idir / "summary.json").read_text())
    ivs = {i: Intervention.model_validate_json((idir / i / "intervention.json").read_text())
           for i in sorted(outcomes) if outcomes[i] in (InterventionOutcome.NUMBERS_ONLY, InterventionOutcome.FLIP)}
    ok = [c for n in (2, 3) for c in itertools.combinations(sorted(ivs), n)
          if len({_family(i) for i in c}) == n and all(_commute(ivs[a], ivs[b]) for a, b in itertools.combinations(c, 2))]
    chosen = random.Random(seed).sample(ok, min(candidates, len(ok)))
    combos = [_combine([ivs[i] for i in c]) for c in chosen]
    frozen = dst / "analysis" / "frozen"
    golds = [label_candidate(task, frozen, iv, dst / "interventions", sandbox) for iv in combos]
    selected = select(golds, QUOTA)
    (dst / "interventions" / "selected.json").write_text(json.dumps(selected, indent=2))
    (dst / "interventions" / "summary.json").write_text(json.dumps({g.intervention_id: g.outcome for g in golds}, indent=2))
    return selected
