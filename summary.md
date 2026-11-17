# Jenna Russell: contributions to the project

CMSC 848N (Fall 2026), *Claims That Survive Evidence Interventions* (Muhammad Islam, Jenna Russell, Aditya Sarkar).
Compiled on 2026-10-24 from the git history and the run outputs in `runs/`.

## At a glance

- **Code.** All 57 commits on `main` (Sep 27–28): the whole pipeline (sandbox, intervention suite, gold labels,
  scoring), the first implementation of every baseline, the dependency-graph method and its ablations, and the
  experiment queues. About 4,000 lines of Python in `claimrev/` and 29 unit tests in `tests/test_core.py`.
- **Suite.**
  - 49 DataSciBench tasks analysed by Codex `gpt-6-luna` (high effort); 46 passed the reproducibility and
    claim checks.
  - About 4,000 candidate corrections generated and labelled automatically.
  - 210 corrections with 1,471 claim-level gold labels used for scoring.
- **Experiments.**
  - The pilot (4 tasks) was run with Codex and five open-weight models.
  - Qwen3.8-27B was run with every revision method on the 4 pilot tasks plus the 42 usable DataSciBench tasks.
  - The Qwen campaign was stopped on Sep 29 when the GPUs were handed over.
- **Write-ups.** `results/pilot.md`, `results/rq_summary.md`, and the proposal in `proposal/`.

## 1. Proposal

- Committed and revised the proposal in LaTeX (`proposal/proposal.tex`) and made the one-page version for P0
  (`proposal/proposal_onepage.tex`).
- Folded Muhammad's questions into it, reframed for reports: dependency depth became RQ4, and the reasoning
  budget became a stretch goal.

## 2. Environment and intervention suite

| Piece | What it does | Code |
|---|---|---|
| Sandbox | Re-runs analysis scripts with no network and bounded resources, and kills agents' background jobs | `claimrev/sandbox.py` |
| Analysis contract and claim schema | Each claim is a sentence template over `results.json` plus an executable check; checks outside a safe grammar, or checks that can never fail, are rejected | `claimrev/prompts/analysis_contract.md`, `claimrev/schema.py`, `claimrev/checks.py` |
| Reproducibility filter | Each analysis is re-run twice in fresh isolated directories and must match exactly (last-bit float noise tolerated) | `claimrev/stages/analyze.py` |
| Stability screen | Drops claims that flip when 5% of rows are removed at random, so labels don't depend on noise | `claimrev/stability.py` |
| Intervention generator | Drop records, deduplicate a segment, drop extremes, unit fixes, group-targeted rescaling, relabels, and null edits to unused columns, each applied as a byte-exact line-level patch | `claimrev/generators.py`, `claimrev/stages/intervene.py` |
| Gold labels | Re-run the frozen analysis on corrected data and label every claim keep / update / reverse (a changed category name counts as a reversal); select a balanced set per task (1 null, 2 numbers-only, 3 flips) | `claimrev/gold.py` |
| Table readers | CSV, Excel, `.npy`, tab-separated, nested input paths, BOM-safe column names | `claimrev/tables/` |
| Harder settings | Script buried among decoys or only a stale draft available (provenance ladder), no named outputs, vague or silent changelogs, several corrections at once | `claimrev/ladder.py`, `claimrev/noexport.py`, `claimrev/stages/combos.py` |
| Multi-round corrections | Three-step chains, the same chain reordered, and round trips, each with per-round gold | `claimrev/stages/rounds.py` |
| Dependency depth | LLM-annotated lineage depth for each claim (still to be checked by a person) | `claimrev/depth.py` |
| Export | Versioned suite plus a review sheet for the gold claims | `claimrev/export.py`, `suite/` |

Problems found in the pilot and fixed are listed in `results/pilot.md` ("Problems found in the environment and
fixed"). Examples: the contract's example leaking into reports, checks that could never fail, corrections applied
to the wrong input file, and an agent that overwrote its own corrected inputs.

## 3. Baselines (first implementation)

`claimrev/stages/revise.py`:

- B0: no revision.
- B1: redo the analysis from scratch on the corrected data.
- B2a: self-critique without tools.
- B2b: tool-using agent with the original code and outputs.
- B3: retrieval (re-run the analysis, then show per-claim evidence).
- The no-code agent setting: inputs only, no analysis code or outputs.

Muhammad's unmerged branch `implement-proposal-baselines` reworks B2a, B2b and B3 to follow the proposal more
closely.

## 4. Method (RQ2) and ablations (RQ3)

- **Dependency graph** (`claimrev/methods/depgraph.py`):
  1. Link each report sentence to the analysis outputs as a template plus check.
  2. Verify that each link reproduces the original sentence.
  3. Re-run the analysis on the corrected data.
  4. Decide keep / update / reverse in code from the checks.
  5. Send only the flagged claims to one rewrite call.
- **No-code variant** (`claimrev/methods/compiled.py`): an agent reconstructs a `claims.py` program and claim
  spec from the report and inputs. It is verified against the original numbers and cached once per analysis.
- **Ablations:** shuffled links, no checks, and re-execution only (no links).
- **Provenance-ladder variants:** script buried among decoys, stale script, no named outputs.

## 5. Evaluation code

- `claimrev/score.py` reports per method:
  - revision recall, over-revision, churn, stale rate
  - label accuracy and accuracy
  - failure rate (failed runs score as an unchanged report)
  - output tokens per correct fix
  - breakdowns by correction outcome and by dependency depth
- `claimrev/score_rounds.py` reports, for multiple rounds: accuracy after each round, disagreement when the
  correction order changes, and what's left over after a round trip.
- Not built yet: bootstrap confidence intervals, the rerun noise floor, the matcher for free-text reports, and
  inter-annotator agreement.

## 6. Infrastructure

- **Agent scaffolds** (`claimrev/agents/`): a minimal ReAct loop over vLLM (it shrinks its output budget as the
  context fills), Codex CLI, Claude Code CLI, and Codex CLI driving a local model.
- **Models:** served five open-weight models with vLLM (Qwen3.8-27B, Qwen3.8-Flash-Next, Laguna-S-2.1,
  K2-Horizon-36B, gpt-oss-20b), with per-request reasoning controls (`scripts/serve_vllm.sh`).
- **Queues:** resumable, prioritised experiment queues that skip finished work (`scripts/queue_*.sh`).

## 7. Results to cite (Qwen3.8-27B)

Each cell is accuracy / output tokens per correct fix. Pilot = 4 tasks, 23 corrections, 172 claims;
dsb_luna = 16 tasks, 81 corrections, 568 claims; dsb_luna_more = 25 tasks, 102 corrections, 710 claims.

| Method | Pilot | dsb_luna | dsb_luna_more |
|---|---|---|---|
| No revision | 0.53 | ~0.40* | ~0.43* |
| Self-critique, no tools | 0.53 | 0.41 | 0.35 |
| Agent with code | 1.00 / 3.7k | 0.97 / 2.9k | 0.99 / 3.1k |
| Retrieval | 0.99 / 1.3k | 0.98 / 1.2k | 0.98 / 1.4k |
| Re-execution only | 0.99 / 1.4k | 0.97 / 1.2k | 0.98 / 1.1k |
| Dependency graph | 0.98 / 3.0k | 0.95 / 3.3k | 0.99 / 2.6k |
| Dependency graph, shuffled links | 0.18 | 0.22 | not run |
| Agent, stale script | 0.96 / 6.1k | 0.93 / 4.7k | 0.94 / 4.7k |
| Dependency graph, stale script† | 0.99 / 1.6k | 0.84 / 1.8k | 0.89 / 2.2k |
| No-code agent | 0.88 / 11.9k | 0.82 / 10.5k | 0.84 / 10.9k |
| No-code dependency graph† | 0.81 / 3.6k | 0.77 / 2.8k | 0.77 / 3.8k |
| Redo from scratch | 0.88 / 12.9k | 0.83 / 8.8k | 0.80 / 12.2k |

\* No revision wasn't run on the DataSciBench suites. This is the share of claims whose gold label is "keep".
† Includes the one-off cost of reconstructing the claim program, spread over that analysis's corrections.
`results/rq_summary.md` leaves this cost out, so its no-code dependency-graph token figures are too low.

Share of runs that failed (scored as an unchanged report), pilot / dsb_luna / dsb_luna_more:

- No-code agent: 0 / 11% / 12%.
- No-code dependency graph: 0 / 12% / 25%.
- Dependency graph with a stale script: 0 / 14% / 11%.

Multi-round corrections on dsb_luna (accuracy after rounds 1/2/3; share of claims whose final text depends on
the correction order; share not back to the original after a round trip):

| Method | Rounds 1/2/3 | Order-dependent | Not restored |
|---|---|---|---|
| Agent with code | 0.90 / 0.92 / 0.92 | 0.07 | 0.03 |
| Dependency graph | 0.92 / 0.89 / 0.89 | 0.08 | 0.02 |
| Re-execution only | 0.89 / 0.89 / 0.89 | 0.10 | 0.03 |
| No-code agent | 0.73 / 0.71 / 0.67 | 0.41 | 0.17 |
| Self-critique, no tools | 0.36 / 0.24 / 0.19 | 0.80 | 0.04 |

Findings:

1. With the analysis code, every method that re-runs it scores 0.95–0.99. The cheapest (retrieval,
   re-execution) win, and the dependency graph adds no accuracy over re-execution. Its links do carry its
   decisions: shuffling them drops accuracy to about 0.2.
2. Without the code, the dependency graph is about 3–4× cheaper than the no-code agent but 5–7 points less
   accurate. On dsb_luna_more the two tie (0.92 vs 0.93) on the corrections where reconstruction succeeded; the
   gap there comes from the 25% of runs where it didn't.
3. Self-critique without tools is no better than leaving the report alone, and on the larger suites it is
   worse: it rewrites 22–38% of claims that should stay the same.
4. Over multiple rounds, methods that re-run the code stay stable and return to the original report after a
   round trip. The no-code agent drifts, and self-critique collapses.
5. Codex `gpt-6-luna` with the code scores 0.99 on the pilot. Laguna-S-2.1 and K2-Horizon pilot results are in
   `results/rq_summary.md`.

## 8. Not finished

- Qwen runs still queued:
  - ablations and multi-round on dsb_luna_r1, dsb_luna_more and the pilot
  - the harder settings
  - the reasoning-budget sweep
- Human check of the gold claims: 0 of 205 rows in `suite/*/claims_review.csv` done. Judgment-claim labels
  haven't started.
- A held-out split. Every usable DataSciBench task has been seen during development, so this needs a second
  benchmark (BLADE or QRData).
