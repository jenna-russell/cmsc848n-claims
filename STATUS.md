# Project status

Last updated 2026-12-10. Keep this file current: whoever finishes a step below updates it in the same commit.

The CMSC 848N final report and presentation are due **Dec 8–10, 2026** (written in Overleaf / `cmsc848n-claims-paper`, now in ICML 2027 format).

## Team

| Who | Owns |
|---|---|
| Muhammad Islam | Baselines, including the v2 (proposal) versions |
| Aditya Sarkar | Evaluation protocol and metrics; uncertainty & analysis |
| Jenna Russell | Suite, dependency-graph method, run infrastructure |

## Decisions

- **Benchmark-first framing (2026-12-04, per Furong's midterm feedback).** Frame the paper around **ClaimRev as a benchmark** plus a diagnostic map of when agents can and cannot revise their own analyses. Present the dependency-graph method as a controlled probe alongside re-execution and agentic baselines, reporting the negative result honestly (links carry its decisions but add no accuracy over re-execution when clean code is available).
- **No held-out split on DataSciBench (2026-12-04).** Every usable DataSciBench task was evaluated with Qwen3.8-27B during September development (Suites A and B). Treat Suites A (`dsb_luna`, 16 tasks) and B (`dsb_luna_more`, 25 tasks) as additional development data, not held-out test data. A true held-out evaluation requires a second benchmark (QRData or BLADE).
- **v2 baselines and strict scoring (2026-10-29).** `critique-v2`, `agent-v2` and `retrieve-v2` replace `critique`, `agent` and `retrieve` for any future runs ([docs/baselines.md](docs/baselines.md)), scored with `uv run claimrev score --run <run> --strict` using **revision F1** as primary metric. Because the September `runs/` outputs were lost on 2026-11-17, recorded September results stay on v1 / lenient scoring / one seed and cannot be re-scored.

- **Held-out split on BLADE and QRData (2026-12-10).** `configs/heldout_tasks.json` (written by `scripts/make_heldout_tasks.py`) defines 26 tasks no method saw during development: all 14 BLADE datasets with their first research question, and 12 QRData files chosen by a fixed rule recorded in the script. Analyst and revisers on this split are Claude (Claude Code CLI, `claude:sonnet`), run on UMIACS Nexus, because the September models are not installed there. To keep one set of methods across the paper, the held-out runs use the same baselines as the recorded results (`critique`, `agent`, `retrieve`), not the `-v2` ones.

## Where things are

- **Code:** this repo (`main`). Unit tests pass with `uv run pytest -q tests` (`pyproject.toml` also sets `testpaths = ["tests"]` so plain `uv run pytest -q` does not collect `external/DataSciBench`).
- **Paper:** `cmsc848n-claims-paper` (Overleaf git repo, ICML 2027 format).
- **Run outputs (`runs/`):** **Lost on 2026-11-17** when the September 8×H100 Linux host was decommissioned. No raw revision outputs remain to re-score or bootstrap.
- **Result summaries:**
  - [results/pilot.md](results/pilot.md) (Sep 27): pilot development split (4 tasks, 23 corrections, 172 claims), recall/over-revision/failure modes, analyst comparison, Qwen3.8-Flash-Next.
  - [results/rq_summary.md](results/rq_summary.md) (Sep 28): RQ1–RQ5 on the development split across Qwen3.8-27B, Laguna-S-2.1, and K2-Horizon-36B.
  - [results/summary.md](results/summary.md) (Oct 24, archived from branch `wip/2026-11-17-sailor-cmsc848n-claims`): adds Qwen3.8-27B on Suite A (`dsb_luna`: 16 tasks, 81 corrections, 568 claims) and Suite B (`dsb_luna_more`: 25 tasks, 102 corrections, 710 claims), including stale-script and multi-round results.
  - Known unresolvable discrepancies between the September notes (up to 0.02 accuracy on two rows: pilot dependency graph 0.99/2.9k vs 0.98/3.0k; pilot no-trace agent 0.89/11.1k vs 0.88/11.9k; and `rq_summary.md` excludes the one-time compile cost from no-code dependency-graph tokens while `summary.md` amortizes it).
- **Preserved suite exports:**
  - Development split: [suite/pilot2_luna/](suite/pilot2_luna/) on `main` (frozen `analysis.py`, `results.json`, `report.json`, patches, gold labels, and unreviewed `claims_review.csv`).
  - Suites A and B: `suite/dsb_luna/` and `suite/dsb_luna_more/` on `main` (copied from branch `wip/2026-11-17-sailor-cmsc848n-claims` on 2026-12-10) (note: `dsb_luna_more` includes `dsb_human_9`, a second independent Codex analysis of the UCI heart-disease task).
  - **Suite importer (`claimrev/suite_import.py`, `claimrev import --run pilot2_luna`):** built and verified on Zaratan; rebuilds `runs/` from `suite/`, re-runs each frozen analysis, and reproduces all 23 pilot gold labels (`adult` `roc_auc` differs by ~1e-6 relative, no label affected).
  - **Offline model bridge (`claimrev/llm.py`, `<model>@offline:<dir>`, `scripts/offline_llm_claude.py`):** allows single-call methods (`critique-v2`, `retrieve-v2`, `depgraph`, `re-execution only`) to run via tool-free `claude -p` calls under full / vague / silent changelogs and simultaneous corrections (69 tests passed, 1 skipped on Zaratan).

## Results so far (all development data, v1 baselines, lenient scoring, 1 seed)

### Development split (4 tasks, 23 corrections, 172 auto-labelled claims)

Accuracy / output tokens per correct fix:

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

\* Excludes the one-time compile agent (`summary.md` reports 3.6k amortized for Qwen). Codex `gpt-6-luna` B2b v1: 0.99 / 0.7k.

### Larger suites (Qwen3.8-27B; Suite A = 16 tasks / 568 claims; Suite B = 25 tasks / 710 claims)

See [results/summary.md](results/summary.md) for full tables:
- **With code:** all re-execution methods score 0.95–0.99; retrieval & re-execution alone are cheapest (1.1k–1.4k tokens/fix); shuffled links collapse to 0.22.
- **No tools (B2a):** 0.41 (Suite A) and 0.35 (Suite B), at or below the keep-label floor (40.7% / 43.4%).
- **Stale script:** B2b agent 0.93 / 0.94; dependency graph 0.84 / 0.89 (14% / 11% run failures); re-execution alone not recorded.
- **Without code:** no-trace agent 0.82 / 0.84; compiled dependency graph 0.77 / 0.77 at ~1/3 the tokens (12% / 25% compile failures; ties at 0.92 vs 0.93 on Suite B when compilation succeeds); B1 redo 0.83 / 0.80.
- **RQ4 (depth) & RQ5 (multi-round):** without code, depth-3 model-output claims drop to 0.31–0.70, and over three rounds self-critique collapses to ~0.19–0.23 (54–80% order disagreement) while the no-trace agent drifts (e.g., 0.86 → 0.77 Qwen; 0.69 → 0.52 Laguna).

## Open work

### Tier 1 — Course final report & code release (due Dec 8–10, 2026)
1. **Paper compilation & 8-page ICML budget** on Overleaf (`cmsc848n-claims-paper`), integrating all September results, H1–H5 verdicts, Limitations, Impact Statement, and AI Use Statement.
2. **Code repo reproducibility:** verified tests (`uv run pytest -q tests`, 69 passed, 1 skipped on Zaratan), updated docs, and archived `results/summary.md`.
3. **New single-call runs with Claude reviser (in progress, awaiting `claude auth login`):** run `critique-v2`, `retrieve-v2`, `depgraph` (+ shuffled links), and `re-execution only` via the offline bridge on `pilot2_luna` under full / vague / silent changelogs and simultaneous corrections (`combos`), scored with `--strict` + revision F1 + paired bootstrap CIs.

4. **Held-out evaluation (done 2026-12-10):** run `heldout_claude` on Nexus, 24 analyses, 123 corrections, all methods plus vague / silent changelogs for re-execution, dependency graph and the agent. Results and reading in [results/heldout.md](results/heldout.md); the development pattern repeats and links add at most +0.02 F1 over re-execution (no changelog only).

### Tier 2 — ICML / Datasets & Benchmarks submission (post-semester, per Furong's feedback)
1. **Hard-setting headroom:** measure plain re-execution and all baselines on vague/silent changelogs, simultaneous corrections, stale/buried scripts, and no-named-outputs.
2. **Provenance dose-response:** implement and run oracle → compiled → shuffled link ablations in the hard settings to establish cleanly when links help.
3. **Rigorous re-run:** run `critique-v2`, `agent-v2`, `retrieve-v2` with `--strict` and revision F1 across three seeds with paired bootstrap CIs.
4. **Realism & second analyst:** add real corrections (dataset errata / versioned datasets) or human-written changelogs, plus a second analyst model producing longer reports with deeper dependency chains for RQ4.
5. **Human review & true held-out split:** review `claims_review.csv`, double-annotate judgment claims (Cohen's κ), and build a frozen held-out split on QRData or BLADE.

## Zaratan (UMD HPC)

- **Location:** `/scratch/zt1/project/cmsc848n/user/jennarus/cmsc848n-claims` (synced with `uv`; run `source ../env.sh` first, then `uv run pytest -q tests`).
- **Allocation status (2026-12-04):** `cmsc848n-class` is at **100.00 / 100 kSU used** (`sbalance`), so paid GPU jobs queue on `AssocGrpBillingMinutes`. `scavenger` QoS is **refused on GPU partitions**; CPU scavenger works, though compute nodes have no internet. No vLLM environment or model weights are installed on Zaratan yet.
- **Model fit (for future GPU runs):** Qwen3.8-27B (~55 GB BF16) fits one 80 GB A100; K2-Horizon needs 2 GPUs and Laguna 4. Compute nodes have no internet, so download weights on the login node.

## Nexus (UMIACS)

- **Location:** `~/cmsc848n-claims` on `nexusclip` (needs the UMD VPN). `uv sync`, then `uv run pytest -q tests` (70 passed; systemd user scopes work on the login node, so the sandbox tests run).
- **Held-out sources:** `external/BLADE` (github.com/behavioral-data/BLADE) and `external/QRData` (github.com/xxxiaol/QRData, with `benchmark/data.zip` unzipped); `external/` is not committed.
- **Slurm:** compute nodes have no systemd user bus, so set `CLAIMREV_NO_SCOPE=1`; `tron` (`--account=nexus`), `clip` and `class` partitions all work.
- **Models:** the Claude Code CLI is signed in there. No vLLM environment or open-model weights are installed.

## Conventions

- Never commit `runs/`. Put summaries in `results/*.md` with the date and the command that produced them.
- Keep v1 method names as they are, since recorded results use them; v2 methods have their own names and output folders.
- Run `uv run pytest -q tests` before pushing. Sandbox tests need Linux (user namespaces and systemd user scopes).
