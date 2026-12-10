"""Command line: claimrev {analyze,intervene,revise,score} --run NAME ...

Run layout: runs/<run>/<task>/{analysis,interventions,revisions/<method>/<intervention>}/
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypeVar

from claimrev.depth import label_depths, load_depths, save_depths
from claimrev.export import export_suite
from claimrev.llm import PendingLLM
from claimrev.ladder import build_ladder
from claimrev.noexport import build_noexport
from claimrev.paths import REPO_ROOT, RUNS_DIR
from claimrev.sandbox import Sandbox
from claimrev.schema import ClaimType, GoldRevision, Report
from claimrev.agents import Usage
from claimrev.score import RevisionScore, score, summarize
from claimrev.stages.analyze import AnalysisRecord, revalidate, run_analysis
from claimrev.score_rounds import order_disagreement, score_chain
from claimrev.stages.combos import build_combo_suite
from claimrev.stages.intervene import regold, run_interventions
from claimrev.stages.rounds import build_chains, prepare, run_chain
from claimrev.stages.revise import RevisionRecord, run_revision
from claimrev.suite_import import import_task
from claimrev.tasks import TaskSpec, load_tasks

T = TypeVar("T")
R = TypeVar("R")


def slug(method: str) -> str:
    """Directory-safe method name: the spec without its URL, plus any reasoning options."""
    head, _, rest = method.partition("@")
    opts = rest.partition("?")[2]
    clean = lambda text: re.sub(r"[^A-Za-z0-9.+-]+", "_", text)  # noqa: E731
    return clean(head) + (f"__{clean(opts)}" if opts else "")


def _method_dir(method: str, args: argparse.Namespace) -> str:
    return (slug(method) + (f"__seed{args.seed}" if args.seed else "")
            + (f"__cl-{args.changelog}" if args.changelog != "full" else ""))


def pmap(fn: Callable[[T], R], items: list[T], workers: int) -> list[R]:
    with ThreadPoolExecutor(max(1, workers)) as pool:
        return list(pool.map(fn, items))


def cmd_analyze(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    if args.retry_unusable:  # another attempt only where the last one is unusable; keep that attempt for the record
        tasks = [t for t in tasks if (args.run_dir / t.id / "analysis" / "record.json").exists()
                 and not _usable(args.run_dir, t)]
        for t in tasks:
            _archive(args.run_dir / t.id, f"attempt_seed{args.seed - 1}")

    def one(task: TaskSpec) -> str:
        try:
            rec = run_analysis(task, args.agent, args.run_dir / task.id / "analysis", sandbox, seed=args.seed)
        except Exception as e:  # one broken task must not stop the batch
            return f"{task.id:10s} CRASHED {type(e).__name__}: {str(e)[:150]}"
        return _describe(task, rec)
    print("\n".join(pmap(one, tasks, args.workers)))


def _describe(task: TaskSpec, rec: AnalysisRecord) -> str:
    v = rec.validation
    return (f"{task.id:10s} usable={rec.usable} reproducible={v.reproducible} claims={len(v.valid_claims)} "
            f"checkable={rec.n_checkable} dropped={len(v.dropped)} turns={rec.agent.usage.turns} "
            f"tokens={rec.agent.usage.input_tokens}/{rec.agent.usage.output_tokens} err={(v.error or '')[:120]}")


def cmd_validate(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    done = [t for t in tasks if (args.run_dir / t.id / "analysis" / "record.json").exists()]
    print("\n".join(pmap(lambda t: _describe(t, revalidate(t, args.run_dir / t.id / "analysis", sandbox)),
                         done, args.workers)))


def cmd_intervene(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    for task in tasks:
        frozen = args.run_dir / task.id / "analysis"
        if not (frozen / "frozen" / "report.json").exists():
            print(f"{task.id}: no frozen analysis, skipped")
            continue
        out = args.run_dir / task.id / "interventions"
        selected = run_interventions(task, frozen, out, sandbox)
        summary = json.loads((out / "summary.json").read_text())
        counts = {k: list(summary.values()).count(k) for k in sorted(set(summary.values()))}
        print(f"{task.id:10s} candidates={len(summary)} outcomes={counts} selected={selected}")


def cmd_regold(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    for task in tasks:
        out = args.run_dir / task.id / "interventions"
        if out.exists():
            print(f"{task.id:10s} relabeled {regold(task, args.run_dir / task.id / 'analysis', out)} interventions")


def cmd_revise(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    only = set(filter(None, args.interventions.split(",")))
    jobs = [(t, i, m) for t in tasks for i in _selected(args.run_dir, t) if not only or i in only for m in args.method]
    if args.skip_existing:
        jobs = [(t, i, m) for t, i, m in jobs
                if not (args.run_dir / t.id / "revisions" / _method_dir(m, args) / i / "record.json").exists()]

    def one(job: tuple[TaskSpec, str, str]) -> str:
        task, iid, method = job
        base = args.run_dir / task.id
        method_dir = _method_dir(method, args)
        try:
            rec = run_revision(task, base / "analysis" / "frozen", base / "interventions" / iid, method,
                               base / "revisions" / method_dir / iid, seed=args.seed, changelog=args.changelog)
        except PendingLLM:  # an offline model call is waiting for its response; no record, retried next time
            return f"{task.id:10s} {iid:40s} {slug(method):28s} PENDING offline model call"
        except Exception as e:  # one broken job must not stop the batch; it is reported and has no record
            return f"{task.id:10s} {iid:40s} {slug(method):28s} CRASHED {type(e).__name__}: {str(e)[:100]}"
        return f"{task.id:10s} {iid:40s} {slug(method):28s} ok={rec.ok} err={(rec.error or '')[:80]}"
    print("\n".join(pmap(one, jobs, args.workers)))


def cmd_score(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    rows: list[tuple[str, str, RevisionScore, Usage]] = []  # (method, outcome, score, usage)
    for task in tasks:
        base = args.run_dir / task.id
        for rec_path in sorted((base / "revisions").glob("*/*/record.json")):
            rec = RevisionRecord.model_validate_json(rec_path.read_text())
            gold = GoldRevision.model_validate_json((base / "interventions" / rec.intervention_id / "gold.json").read_text())
            sc = score(gold, rec.revised if not args.strict or _strict_ok(rec, gold) else None)
            setting = rec_path.parent.parent.name  # method slug plus any __seed<n> / __cl-<mode> (never pooled)
            if args.by_depth:
                depths = load_depths(base / "analysis" / "frozen")
                for d in sorted({depths.get(c.claim_id, 0) for c in sc.claims}):
                    part = sc.model_copy(update={"claims": [c for c in sc.claims if depths.get(c.claim_id, 0) == d]})
                    rows.append((setting, f"depth{d}" if d else "depth?", part, Usage()))
            else:
                rows.append((setting, gold.outcome.value, sc, rec.usage))
    groups = sorted({(m, o if (args.by_outcome or args.by_depth) else "all") for m, o, _, _ in rows})
    print(f"{'method':40s} {'outcome':12s} {'inst':>4s} {'claims':>6s} {'recall':>7s} {'prec':>6s} {'f1':>6s} {'over':>6s} "
          f"{'churn':>6s} {'stale':>6s} {'lbl_acc':>7s} {'acc':>6s} {'fail':>5s} {'out_tok':>8s} {'tok/fix':>8s}")
    for method, outcome in groups:
        sel = [(s, u) for m, o, s, u in rows if m == method and (outcome == "all" or o == outcome)]
        summ = summarize([s for s, _ in sel])
        out_tok = sum(u.output_tokens for _, u in sel)
        fixes = sum(c.correct for s, _ in sel for c in s.should_change)
        f = lambda x: f"{x:.2f}" if x is not None else "  -"  # noqa: E731
        per_fix = f"{out_tok / fixes:8.0f}" if fixes and out_tok else "       -"
        print(f"{method:40s} {outcome:12s} {summ.n_instances:4d} {summ.n_claims:6d} {f(summ.revision_recall):>7s} "
              f"{f(summ.revision_precision):>6s} {f(summ.revision_f1):>6s} "
              f"{f(summ.over_revision_rate):>6s} {f(summ.churn_rate):>6s} {f(summ.stale_rate):>6s} "
              f"{f(summ.label_accuracy):>7s} {f(summ.accuracy):>6s} {summ.failure_rate:5.2f} {out_tok:8d} {per_fix}")


def _strict_ok(rec: RevisionRecord, gold: GoldRevision) -> bool:
    """The v2 validation, applied at scoring time to every method: a revision counts only if the run ended without an
    error and returned every original claim exactly once."""
    if rec.revised is None or rec.error:
        return False
    ids = [r.claim_id for r in rec.revised.revisions]
    return len(ids) == len(set(ids)) and set(ids) == {g.claim_id for g in gold.labels}


def cmd_export(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    dest = REPO_ROOT / "suite" / args.run
    n = export_suite(args.run_dir, tasks, dest)
    print(f"exported {n} claims to {dest.relative_to(REPO_ROOT)}")


def cmd_import(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    """Rebuild runs/<run> from suite/<run> and verify it by re-execution (see claimrev.suite_import)."""
    suite_dir = REPO_ROOT / "suite" / args.run

    def one(task: TaskSpec) -> str | None:
        try:
            check = import_task(task, suite_dir, args.run_dir, sandbox)
        except Exception as e:  # one broken task must not stop the batch
            return f"{task.id:10s} CRASHED {type(e).__name__}: {str(e)[:150]}"
        if check is None:
            return None
        return (f"{task.id:10s} ok={check.ok} analysis_reproduces={check.analysis_reproduces} "
                f"corrections={len(check.reproduced)}/{check.corrections} mismatched={sorted(check.mismatched)}")
    print("\n".join(filter(None, pmap(one, tasks, args.workers))))


def cmd_depth(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    endpoint = args.agent.partition(":")[2] if args.agent.startswith("react:") else args.agent

    def one(task: TaskSpec) -> str:
        frozen = args.run_dir / task.id / "analysis" / "frozen"
        if not (frozen / "report.json").exists():
            return f"{task.id:10s} no frozen analysis"
        try:
            labels = label_depths(frozen, endpoint)
        except Exception as e:  # noqa: BLE001 - report and continue
            return f"{task.id:10s} FAILED {type(e).__name__}: {str(e)[:120]}"
        save_depths(frozen, labels)
        return f"{task.id:10s} " + " ".join(f"{l.claim_id}={l.depth}" for l in labels.labels)
    print("\n".join(pmap(one, tasks, args.workers)))


def cmd_combos(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    dst = RUNS_DIR / args.out

    def one(task: TaskSpec) -> str:
        return f"{task.id:10s} selected={build_combo_suite(task, args.run_dir, dst, sandbox)}"
    print("\n".join(pmap(one, tasks, args.workers)))


def cmd_noexport(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    def one(task: TaskSpec) -> str:
        a = args.run_dir / task.id / "analysis"
        if not (a / "frozen" / "analysis.py").exists():
            return f"{task.id:10s} no frozen analysis"
        st = build_noexport(a / "frozen", task.inputs(), sandbox, a / "noexport_check")
        return f"{task.id:10s} ok={st.ok} renamed={st.renamed} kept={st.kept} {st.reason[:80]}"
    print("\n".join(pmap(one, tasks, args.workers)))


def cmd_ladder(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    decoy_runs = list(filter(None, args.decoy_runs.split(",")))

    def one(task: TaskSpec) -> str:
        frozen = args.run_dir / task.id / "analysis" / "frozen"
        if not (frozen / "analysis.py").exists():
            return f"{task.id:10s} no frozen analysis"
        if (frozen / "ladder" / "ladder.json").exists() and not args.force:
            return f"{task.id:10s} exists"
        others = [RUNS_DIR / r / task.id / "analysis" / "frozen" / "analysis.py" for r in decoy_runs]
        st = build_ladder(frozen, task.inputs(), args.agent, sandbox, frozen.parent / "ladder_check", others)
        drafts = [f"{d.reproduced}/{d.claims}" for d in st.stale]
        return f"{task.id:10s} stale={drafts} buried={len(st.buried)} attempts={st.attempts} rejected={st.rejected}"
    print("\n".join(pmap(one, tasks, args.workers)))


def cmd_chains(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    for task in tasks:
        base = args.run_dir / task.id
        if not (base / "interventions" / "summary.json").exists():
            continue
        for chain in build_chains(task, base / "interventions"):
            golds = prepare(task, base / "analysis" / "frozen", base / "interventions", chain,
                            base / "rounds" / chain.id, sandbox)
            print(f"{task.id:10s} {chain.id:10s} steps={chain.steps} outcomes={[g.outcome.value for g in golds]}")


def cmd_rounds(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    jobs = [(t, d, m) for t in tasks for d in sorted((args.run_dir / t.id / "rounds").glob("*/chain.json"))
            for m in args.method]
    if args.skip_existing:
        def done(d: Path, m: str) -> bool:
            n = len(json.loads(d.read_text())["steps"])
            md = slug(m) + (f"__seed{args.seed}" if args.seed else "")
            return all((d.parent / md / f"step{k}" / "record.json").exists() for k in range(1, n + 1))
        jobs = [(t, d, m) for t, d, m in jobs if not done(d, m)]

    def one(job: tuple[TaskSpec, Path, str]) -> str:
        task, chain_json, method = job
        method_dir = slug(method) + (f"__seed{args.seed}" if args.seed else "")
        try:
            recs = run_chain(task, args.run_dir / task.id / "analysis" / "frozen", chain_json.parent, method,
                             method_dir, seed=args.seed)
        except Exception as e:  # one broken chain must not stop the batch
            return f"{task.id:10s} {chain_json.parent.name:10s} {method_dir:36s} CRASHED {type(e).__name__}: {str(e)[:100]}"
        return f"{task.id:10s} {chain_json.parent.name:10s} {method_dir:36s} ok={[r.ok for r in recs]}"
    print("\n".join(pmap(one, jobs, args.workers)))


def cmd_score_rounds(args: argparse.Namespace, tasks: list[TaskSpec], sandbox: Sandbox) -> None:
    rows: dict[str, dict[str, list]] = {}
    finals: dict[tuple[str, str], dict[str, object]] = {}
    for task in tasks:
        base = args.run_dir / task.id
        for chain_json in sorted((base / "rounds").glob("*/chain.json")):
            for method_dir in sorted(p.name for p in chain_json.parent.iterdir() if p.is_dir() and not p.name.startswith("step")):
                sc = score_chain(base / "analysis" / "frozen", chain_json.parent, method_dir)
                if sc is None:
                    continue
                rows.setdefault(method_dir, {}).setdefault(sc.kind, []).append(sc.state_accuracy)
                finals.setdefault((method_dir, task.id), {})[sc.kind] = sc.final_states
    print(f"{'method':40s} {'chain: acc after r1/r2/r3':28s} {'order disagree':>14s} {'roundtrip residue':>17s}")
    for method_dir, kinds in sorted(rows.items()):
        chain = kinds.get("chain", [])
        mean = [sum(a[i] for a in chain) / len(chain) for i in range(3)] if chain and all(len(a) == 3 for a in chain) else []
        dis = []
        for (m, tid), f in finals.items():
            if m == method_dir and "chain" in f and "reordered" in f:
                base = args.run_dir / tid
                report = Report.model_validate_json((base / "analysis" / "frozen" / "report.json").read_text())
                final_path = base / "rounds" / "chain" / "step3" / "rerun" / "results.json"
                final = json.loads(final_path.read_text()) if final_path.exists() else None
                claims = [c for c in report.claims if c.type != ClaimType.JUDGMENT]
                dis.append(order_disagreement(f["chain"], f["reordered"], claims, final))
        rt = kinds.get("roundtrip", [])
        residue = 1 - sum(a[-1] for a in rt) / len(rt) if rt else None
        fmt = lambda x: f"{x:.2f}" if x is not None else "-"  # noqa: E731
        print(f"{method_dir:40s} {'/'.join(f'{x:.2f}' for x in mean) or '-':28s} "
              f"{fmt(sum(dis) / len(dis) if dis else None):>14s} {fmt(residue):>17s}")


def _archive(task_dir: Path, name: str) -> None:
    """Move a task's analysis and everything built on it into task_dir/<name>/."""
    (task_dir / name).mkdir()
    for part in ("analysis", "interventions", "revisions", "rounds"):
        if (task_dir / part).exists():
            (task_dir / part).rename(task_dir / name / part)


def _usable(run_dir: Path, task: TaskSpec) -> bool:
    record = run_dir / task.id / "analysis" / "record.json"
    return record.exists() and AnalysisRecord.model_validate_json(record.read_text()).usable


def _selected(run_dir: Path, task: TaskSpec) -> list[str]:
    path = run_dir / task.id / "interventions" / "selected.json"
    return json.loads(path.read_text()) if path.exists() else []


def main() -> None:
    p = argparse.ArgumentParser(prog="claimrev")
    p.add_argument("command", choices=["analyze", "validate", "intervene", "regold", "revise", "score", "export", "chains", "rounds",
                                          "score-rounds", "depth", "combos", "noexport", "ladder", "import"])
    p.add_argument("--run", required=True, help="run name under runs/")
    p.add_argument("--tasks", default="", help="comma-separated task ids (default: all pilot tasks)")
    p.add_argument("--agent", default="react:qwen3.8-27b@http://localhost:8000/v1")
    p.add_argument("--method", action="append", default=[], help="revision method spec (repeatable)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="", help="combos: name of the new run to create")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--interventions", default="", help="revise: comma-separated intervention ids (default: all selected)")
    p.add_argument("--by-outcome", action="store_true", help="score: break results down by correction outcome")
    p.add_argument("--changelog", choices=["full", "vague", "silent"], default="full",
                   help="revise: what the reviser is told about the correction")
    p.add_argument("--skip-existing", action="store_true", help="revise/rounds: skip jobs that already have records")
    p.add_argument("--by-depth", action="store_true", help="score: break results down by claim dependency depth")
    p.add_argument("--strict", action="store_true",
                   help="score: count a revision as failed if its run ended in an error or it does not return every claim once")
    p.add_argument("--decoy-runs", default="", help="ladder: comma-separated runs whose analyses of the same task are decoys")
    p.add_argument("--force", action="store_true", help="ladder: rebuild even if built")
    p.add_argument("--retry-unusable", action="store_true",
                   help="analyze: re-run only tasks whose analysis is unusable (previous attempt moved to <task>/attempt_seed<seed-1>/)")
    args = p.parse_args()
    args.run_dir = RUNS_DIR / args.run
    wanted = set(filter(None, args.tasks.split(",")))
    tasks = [t for t in load_tasks() if not wanted or t.id in wanted]
    if args.command not in ("analyze", "validate", "import"):  # everything downstream uses only usable analyses
        tasks = [t for t in tasks if _usable(args.run_dir, t)]
    commands = {"analyze": cmd_analyze, "validate": cmd_validate, "intervene": cmd_intervene, "regold": cmd_regold, "revise": cmd_revise, "score": cmd_score,
                "export": cmd_export, "chains": cmd_chains, "rounds": cmd_rounds, "score-rounds": cmd_score_rounds,
                "depth": cmd_depth, "combos": cmd_combos,
                "noexport": cmd_noexport, "ladder": cmd_ladder, "import": cmd_import}
    commands[args.command](args, tasks, Sandbox())


if __name__ == "__main__":
    main()
