# Project status

Last updated 2026-10-29. Keep this file current: whoever finishes a step below updates it in the same commit.

Midterm package is due **Nov 1** (written in Overleaf; ask Jenna for access). The evaluation freeze is **Nov 10**, and
the final report and presentation are due **Dec 8–10**.

## Team

| Who | Owns |
|---|---|
| Muhammad Islam | Baselines, including the v2 (proposal) versions |
| Aditya Sarkar | Evaluation protocol and metrics; the three-experiment plan for the midterm |
| Jenna Russell | Suite, dependency-graph method, run infrastructure |

## Decisions (2026-10-29)

- **v2 baselines from now on.** `critique-v2`, `agent-v2` and `retrieve-v2` replace `critique`, `agent` and `retrieve` for
  every remaining run. The v1 results stay as preliminary evidence. What changed: [docs/baselines.md](docs/baselines.md).
- **Primary metric: revision F1**, reported with recall and over-revision. Precision is correct fixes over all claims a
  method changed; edits that keep every printed number (churn) do not count as changes.
- **Score every method with `--strict`.** It applies the v2 validation at scoring time: a run that ended in an error or
  does not return every claim exactly once counts as failed. Existing runs are re-scored, not re-run.
- **The midterm shows only Experiments 1–3** (below). Dependency depth (RQ4), multi-round corrections (RQ5), analyst
  comparisons and results on other suites are held back for the final report. They can stay in this repo.
- **Held-out split:** the 44 tasks in [configs/dsb_tasks.json](configs/dsb_tasks.json) and
  [configs/dsb_more_tasks.json](configs/dsb_more_tasks.json), excluding `dsb_human_9` (the development heart task).
  Do not look at revision results on any `dsb_*` run before the freeze.

## Where things are

- **Code:** this repo, `main`.
- **Run outputs** (`runs/`, not in git): `/home/jenna/cmsc848n-claims/runs/` on the Linux machine used for the
  Sept 27–28 campaign (user `jenna`, 8×H100, model weights under `/scratch/jenna/cmsc848n`). That host still needs
  confirming (ask Jenna). Revision runs need `runs/pilot2_luna/`: the frozen analyses, corrected inputs and
  `interventions/selected.json`. The `suite/` export in git is not enough to run from.
- **Result summaries:** [results/pilot.md](results/pilot.md) (Sept 27) and [results/rq_summary.md](results/rq_summary.md)
  (Sept 28). They disagree slightly on two rows (Qwen no-trace agent 0.91 vs 0.89, Qwen B1 0.90 vs 0.88), so regenerate
  numbers with the current scorer before quoting them.
- **Development suite:** [suite/pilot2_luna/](suite/pilot2_luna/), plus the human review sheet
  `suite/pilot2_luna/claims_review.csv`, which nobody has filled in yet.

## Results so far (development split)

Four DataSciBench tasks (heart `human_9`, penguins `human_11`, adult `human_12`, Pima `csv_excel_32`) analysed by Codex
`gpt-6-luna` (high effort): 31 claims (23 with checks), 23 corrections (4 null, 8 numbers-only, 11 conclusion-flipping)
and 172 automatically labelled claim instances (92 keep, 69 update, 11 reverse); 5 judgment-claim instances await human
labels. Revisers are Qwen3.8-27B, Laguna-S-2.1 and K2-Horizon-36B (BF16, vLLM 0.30), with Codex as an API reference.
One seed, lenient (v1) scoring.

Accuracy over 172 claims / output tokens per correct fix:

| Setting | Method | Qwen3.8-27B | Laguna-S-2.1 | K2-Horizon |
|---|---|---|---|---|
| — | B0 no revision | 0.53 | 0.53 | 0.53 |
| No tools | B2a self-critique (v1) | 0.53 | 0.57 | 0.53 |
| With code | B2b agent (v1) | 1.00 / 3.7k | 1.00 / 7.3k | 0.99 / 3.3k |
| | B3 retrieval (v1) | 0.99 / 1.3k | 0.98 / 0.2k | 0.99 / 0.7k |
| | Dependency graph (ours) | 0.99 / 2.9k | 0.98 / 1.0k | 0.99 / 1.9k |
| | no links (re-execution only) | 0.99 / 1.4k | 0.95 / 0.6k | 0.99 / 0.9k |
| | no checks | 0.99 | 0.93 | 0.99 |
| | shuffled links | 0.18 | 0.22 | 0.17 |
| Without code | No-trace agent | 0.89 / 11.1k | 0.78 / 30.0k | 0.78 / 16.5k |
| | Dependency graph, compiled (ours) | 0.81 / 1.9k* | 0.84 / 0.1k* | 0.78 / 1.0k* |
| | B1 redo from scratch | 0.88 / 12.9k | 0.75 / 53.5k | 0.76 / 17.4k |

\* Excludes the one-time compile agent, which is logged only in the run diagnostics.

- **Experiment 1 (do current agents revise correctly?)** Single-call self-critique is no better than no revision. Given
  the exact old and new outputs (re-execution only), the same models reach 0.95–0.99. With the code, the v1 agent is near
  perfect (Codex 0.99 recall, Qwen 1.00). Without the code, Qwen's recall drops to 0.88 with 0.07 over-revision.
  Redoing the analysis is noisy: gpt-oss-20b's reruns rewrote 71% of claims after null corrections.
- **Experiment 2 (do claim–evidence links help?)** Shuffling the links collapses our method to 0.17–0.22, so it depends
  on them, but exact links only match re-execution alone. Without the code the result is mixed, and 22–26% of Laguna's
  and K2's compile runs never finish.
- **Experiment 3 (is it cheaper?)** Our method costs less than the agent and far less than redoing the analysis, but
  about twice as much as re-execution alone. Removing records changes 51 of 60 claims, while 8 of 11
  conclusion-flipping corrections change only 1–2 of 7.
- **Approximate revision F1** for Experiment 1, from the rounded rates in `results/pilot.md`: Codex agent 0.99, Qwen
  agent 1.00, Qwen no-trace 0.86, Qwen B1 0.80, Qwen self-critique 0.16, gpt-oss agent 0.77, gpt-oss B1 0.24, gpt-oss
  self-critique 0.15. Exact values come from `claimrev score --strict`.
- **Done but held for the final report** (details in `results/rq_summary.md` and `results/pilot.md`): dependency depth,
  repeated corrections, models as analysts, and Qwen3.8-Flash-Next as a reviser.

## Open work, in priority order

1. **Run the v2 baselines on the development split** for Qwen3.8-27B, Laguna-S-2.1 and K2-Horizon (and optionally
   Codex); see the commands below. The midterm report has TBD cells waiting for these numbers. Estimated cost is about
   2.9M output tokens in total.
2. **Re-score everything** with `--strict` and send the output to Jenna, so the report's tables can switch to exact F1.
3. **Check what the Sept 28 queues finished** in `runs/logs/campaign.log`: other analysts' suites, seeds 1–2, the
   reasoning-budget sweep, the harder settings, and the `dsb_*` suites. Do not open `dsb_*` revision results.
4. **Coarse-link and oracle-link ablations.** Not implemented yet. Oracle links can reuse the analyst's claim templates
   once a person has reviewed them.
5. **Human review** of every template and check in `suite/pilot2_luna/claims_review.csv`, plus two-annotator labels for
   judgment claims (report Cohen's κ).
6. **Held-out split:** build Codex and Qwen analyses for the 44 tasks, freeze on Nov 10, then run the priority tiers on
   Nov 11–22 with three seeds (`scripts/queue_suite.sh`, already switched to v2).
7. **Second benchmark** (QRData or BLADE), a stretch goal if time allows.

## How to run the v2 baselines

On the machine that has `runs/pilot2_luna/` and the vLLM environment (see the README for setup):

```bash
git pull origin main
scripts/serve_vllm.sh qwen3.8-27b 0 8007 &        # one model server per preset, each on its own port
scripts/queue_v2.sh qwen3.8-27b 8007              # critique-v2, retrieve-v2, agent-v2 on pilot2_luna; resumable
# repeat for laguna-s-2.1 (4 GPUs) and k2-horizon-36b (2 GPUs) on other ports
uv run claimrev revise --run pilot2_luna --skip-existing --method "agent-v2:codex:gpt-6-luna:high"   # optional reference
uv run claimrev score --run pilot2_luna --strict                  # adds prec and f1 columns
uv run claimrev score --run pilot2_luna --strict --by-outcome
```

Every queue step writes a line to `runs/logs/campaign.log` when it finishes. The ladder agents (`agent-buried`,
`agent-stale`, `agent-noexport`) have no v2 version yet; they still run without a critique step.

## Running on Zaratan (class allocation)

- **Log in** with `ssh <directoryID>@login.zaratan.umd.edu`, using your university passphrase plus Duo, or connect
  through the UMD VPN. `sbalance` should list `cmsc848n-class`.
- **Submit with Slurm**, charging the class: `#SBATCH -A cmsc848n-class`, `#SBATCH --partition=gpu`,
  `#SBATCH --gpus=a100:1`. Use one A100 unless the project needs more. H100s cost three times as many service units,
  and the course asks you to check before submitting multi-GPU or long jobs.
- **Model fit:** Qwen3.8-27B (about 55 GB in BF16) fits one 80 GB A100, though `--max-model-len` may need lowering.
  K2-Horizon needs 2 GPUs and Laguna 4, so ask the instructor first.
- **Files:** put work in `/scratch/zt1/project/<project>/`, not your home directory. Compute nodes have no internet, so
  download weights on the login node. Copy `runs/pilot2_luna/` over from the original machine before running anything.

## Conventions

- Never commit `runs/`. Put summaries in `results/*.md` with the date and the command that produced them.
- Keep v1 method names as they are, since the recorded results use them; v2 methods have their own names and output
  folders.
- Run `uv run pytest -q` before pushing. Sandbox tests need Linux (user namespaces and systemd user scopes).
