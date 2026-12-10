"""Score a run with exact revision F1 and a bootstrap over corrections, and print a Markdown table.

Usage:  uv run python scripts/heldout_report.py --run heldout_claude --tasks a,b,c [--reference reexec_...]

For each method setting (method slug plus any __cl-<mode> suffix) this pools the claims of all scored corrections
and reports accuracy, revision recall / precision / F1, over-revision, failure rate and output tokens per correct
fix. Intervals are 95% percentile intervals from resampling corrections with replacement (claims within a
correction are correlated, so the correction is the unit). With --reference, it also reports the paired difference
in F1 and accuracy against that setting on the corrections both have, resampling the same corrections for both.
Scoring is the default (lenient) rule of `claimrev score`: a parseable revision is scored even if the run ended in
an error.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from claimrev.gold import GoldRevision
from claimrev.paths import RUNS_DIR
from claimrev.score import RevisionScore, score, summarize
from claimrev.stages.revise import RevisionRecord

DRAWS = 10_000


def load(run: Path, tasks: list[str]) -> dict[str, dict[tuple[str, str], tuple[RevisionScore, int]]]:
    """setting -> (task, correction) -> (score, output tokens)."""
    out: dict[str, dict[tuple[str, str], tuple[RevisionScore, int]]] = {}
    for task in tasks:
        base = run / task
        for rec_path in sorted((base / "revisions").glob("*/*/record.json")):
            rec = RevisionRecord.model_validate_json(rec_path.read_text())
            gold = GoldRevision.model_validate_json(
                (base / "interventions" / rec.intervention_id / "gold.json").read_text())
            out.setdefault(rec_path.parent.parent.name, {})[(task, rec.intervention_id)] = (
                score(gold, rec.revised), rec.usage.output_tokens)
    return out


def interval(values: list[float]) -> tuple[float, float]:
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def stats(scores: list[RevisionScore]) -> tuple[float, float]:
    s = summarize(scores)
    return s.revision_f1 or 0.0, s.accuracy or 0.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--reference", default="", help="setting to take paired differences against")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default="", help="also write the numbers to this JSON file")
    args = p.parse_args()
    data = load(RUNS_DIR / args.run, args.tasks.split(","))
    rng = random.Random(args.seed)
    dump: dict[str, dict] = {}

    print("| setting | corrections | claims | acc [95% CI] | F1 [95% CI] | recall | prec | over-rev | fail | tok/fix |"
          + (" dF1 vs ref [95% CI] | dAcc vs ref [95% CI] |" if args.reference else ""))
    print("|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if args.reference else ""))
    for setting in sorted(data):
        keys = sorted(data[setting])
        scores = [data[setting][k][0] for k in keys]
        s = summarize(scores)
        f1, acc = stats(scores)
        draws = [stats([scores[rng.randrange(len(scores))] for _ in scores]) for _ in range(DRAWS)]
        f_lo, f_hi = interval([d[0] for d in draws])
        a_lo, a_hi = interval([d[1] for d in draws])
        fixes = sum(c.correct for sc in scores for c in sc.should_change)
        tokens = sum(data[setting][k][1] for k in keys)
        f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
        row = (f"| {setting} | {len(keys)} | {s.n_claims} | {acc:.3f} [{a_lo:.3f}, {a_hi:.3f}] | "
               f"{f1:.3f} [{f_lo:.3f}, {f_hi:.3f}] | {f(s.revision_recall)} | {f(s.revision_precision)} | "
               f"{f(s.over_revision_rate)} | {s.failure_rate:.3f} | {tokens / fixes:.0f} |" if fixes and tokens else
               f"| {setting} | {len(keys)} | {s.n_claims} | {acc:.3f} [{a_lo:.3f}, {a_hi:.3f}] | "
               f"{f1:.3f} [{f_lo:.3f}, {f_hi:.3f}] | {f(s.revision_recall)} | {f(s.revision_precision)} | "
               f"{f(s.over_revision_rate)} | {s.failure_rate:.3f} | - |")
        dump[setting] = {"corrections": len(keys), "claims": s.n_claims, "acc": acc, "acc_ci": [a_lo, a_hi], "f1": f1,
                         "f1_ci": [f_lo, f_hi], "recall": s.revision_recall, "precision": s.revision_precision,
                         "over_revision": s.over_revision_rate, "stale": s.stale_rate, "fail": s.failure_rate,
                         "tokens_per_fix": tokens / fixes if fixes and tokens else None}
        if args.reference:
            if setting == args.reference or args.reference not in data:
                row += " - | - |"
            else:
                shared = sorted(set(keys) & set(data[args.reference]))
                mine = [data[setting][k][0] for k in shared]
                ref = [data[args.reference][k][0] for k in shared]
                diffs = []
                for _ in range(DRAWS):
                    idx = [rng.randrange(len(shared)) for _ in shared]
                    a, b = stats([mine[i] for i in idx]), stats([ref[i] for i in idx])
                    diffs.append((a[0] - b[0], a[1] - b[1]))
                (d_lo, d_hi), (e_lo, e_hi) = interval([d[0] for d in diffs]), interval([d[1] for d in diffs])
                a, b = stats(mine), stats(ref)
                dump[setting].update(ref_corrections=len(shared), d_f1=a[0] - b[0], d_f1_ci=[d_lo, d_hi],
                                     d_acc=a[1] - b[1], d_acc_ci=[e_lo, e_hi])
                row += (f" {a[0] - b[0]:+.3f} [{d_lo:+.3f}, {d_hi:+.3f}] |"
                        f" {a[1] - b[1]:+.3f} [{e_lo:+.3f}, {e_hi:+.3f}] |")
        print(row)
    if args.json:
        Path(args.json).write_text(json.dumps(dump, indent=2) + "\n")


if __name__ == "__main__":
    main()
