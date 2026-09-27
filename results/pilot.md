# Pilot results (2026-09-27)

Status: in progress. Numbers below are from a pilot on the development split; they are not held-out results.

## Setup

- **Reference suite** (`suite/pilot2_luna/`): 4 DataSciBench tasks (heart/human_9, penguins/human_11,
  adult/human_12, pima/csv_excel_32), each analysed once by Codex CLI with `gpt-6-luna` (high effort) under the
  report contract. 31 claims (23 with executable checks); all four analyses reproduce bit-for-bit in the
  network-isolated sandbox and no claim was dropped by the stability screen.
- **Corrections**: 770 candidate corrections generated and labelled by re-running the frozen analysis;
  23 selected (per task: up to 1 null, 2 numbers-only, 3 conclusion-flipping), 172 claim-level gold labels.
- **Revision methods**: B0 no revision; B2a self-critique without tools (one call); B2b tool-using agent with
  the original code/outputs and read-only corrected inputs; B1 redo the analysis from scratch on corrected data.

## Revision results (claim level, pooled over 23 corrections)

A failed revision (no valid output) is scored as leaving the report unchanged; `Fail` is the share of failed runs.

| Reviser / method | Recall | Over-revision | Churn | Stale | Label acc. | Accuracy | Fail | Output tokens |
|---|---|---|---|---|---|---|---|---|
| Codex gpt-6-luna, B2b agent (with code) | 0.99 | 0.00 | 0.00 | 0.00 | 0.97 | 0.99 | 0.00 | 52k |
| Qwen3.8-27B, B2b agent (with code) | 1.00 | 0.00 | 0.00 | 0.00 | 0.99 | 1.00 | 0.00 | 292k |
| Qwen3.8-27B, no-trace agent | 0.88 | 0.07 | 0.02 | 0.03 | 0.94 | 0.91 | 0.00 | 786k |
| Qwen3.8-27B, B1 rerun | 0.80 | 0.01 | 0.01 | 0.01 | 0.96 | 0.90 | 0.00 | 773k |
| Qwen3.8-27B, B2a critique | 0.16 | 0.15 | 0.01 | 0.17 | 0.55 | 0.53 | 0.13 | 451k |
| Qwen3.8-Flash-Next, B2b agent (with code) | 1.00 | 0.05 | 0.01 | 0.00 | 0.97 | 0.97 | 0.00 | 263k |
| Qwen3.8-Flash-Next, no-trace agent | 0.81 | 0.08 | 0.02 | 0.07 | 0.91 | 0.87 | 0.04 | 644k |
| Qwen3.8-Flash-Next, B1 rerun (21/23; 2 crashed, fixed) | 0.85 | 0.08 | 0.02 | 0.00 | 0.94 | 0.89 | 0.00 | 688k |
| Qwen3.8-Flash-Next, B2a critique | 0.19 | 0.25 | 0.00 | 0.00 | 0.55 | 0.49 | 0.00 | 414k |
| gpt-oss-20b, B2b agent (with code) | 0.65 | 0.02 | 0.04 | 0.33 | 0.77 | 0.81 | 0.09 | 239k |
| gpt-oss-20b, B2a critique | 0.14 | 0.13 | 0.00 | 0.31 | 0.56 | 0.53 | 0.00 | 65k |
| gpt-oss-20b, B1 rerun | 0.28 | 0.48 | 0.11 | 0.24 | 0.55 | 0.41 | 0.13 | 256k |
| B0 none | 0.00 | 0.00 | 0.00 | 1.00 | 0.53 | 0.53 | 0.00 | 0 |

Laguna-S-2.1 (poolside) and K2-Horizon (IFM) are running; B3 retrieval-assisted revision is implemented and queued.

### The same models as analysts (stage 1, 4 pilot tasks)

| Analyst | Usable analyses | Checkable claims kept | Dropped (fragile / invalid) | Median output tokens | Median input tokens |
|---|---|---|---|---|---|
| Codex gpt-6-luna (high) | 4/4 | 23 | 0 / 0 | 12k | 418k |
| Qwen3.8-27B | 3/4 (heart hit the context limit; re-running) | 29 | 0 / 0 | 50k | 1,596k |
| Qwen3.8-Flash-Next | 2/4 (adult: no report in 60 turns; pima: not reproducible) | 19 | 2 / 0 | 68k | 3,039k |
| gpt-oss-20b | 1/4 | 3 | 4 / 4 | 23k | 562k |

Open models write longer, richer reports but need 4-7x the output tokens and far more context, and they fail
the reproducibility contract more often (an unseeded neural network in Flash-Next's pima analysis).

By correction outcome (`claimrev score --run pilot2_luna --by-outcome`):

| Reviser / method | Numbers-only: recall | Flip: recall | Flip: stale | Null: over-revision | Output tokens per correct fix |
|---|---|---|---|---|---|
| Codex gpt-6-luna, B2b agent | 1.00 | 0.97 | 0.00 | 0.00 | 343 (numbers-only) / 928 (flip) |
| gpt-oss-20b, B2b agent | 0.61 | 0.72 | 0.24 | 0.00 | 2,398 / 5,301 |
| gpt-oss-20b, B2a critique | 0.14 | 0.14 | 0.21 | 0.10 | 3,742 / 7,561 |
| gpt-oss-20b, B1 rerun | 0.37 | 0.10 | 0.34 | 0.71 | 4,935 / 36,349 |

Reading the tables:
- **With the original code and corrected data, a frontier agent revises this pilot suite almost perfectly**
  (Codex gpt-6-luna: 0.99 accuracy; its one miss is a hedge mismatch). An earlier run looked worse only because
  that agent overwrote its own corrected inputs (see taxonomy); with read-only inputs the re-run is clean.
  The suite in this setting is too easy to separate strong methods. Headroom is in (a) weaker/cheaper models,
  (b) settings without the original code (B1-style), (c) corrections near decision thresholds, (d) judgment
  claims, and (e) multiple rounds of corrections.
- An open 27B model on one GPU (Qwen3.8-27B) matches the frontier agent when it has the code (1.00), and the
  much larger Qwen3.8-Flash-Next is no better (0.97), so the with-code setting is saturated for strong models. gpt-oss-20b with the same tools is much weaker (0.81),
  mostly by leaving claims stale (33%).
- **Without the analysis code (no-trace), accuracy drops to 0.91 and over-revision appears (19% of claims
  after null corrections; flip recall 0.86)**: the agent must reconstruct how each number was computed. This is the setting where
  recorded claim-to-computation links should matter, and the natural main setting for the method comparison.
- Without tools (B2a) a model cannot know the new numbers, so it hedges ("may differ") instead of updating.
- Redoing the analysis from scratch (B1) makes different analytic choices than the reference, so its numbers
  rarely match, and it rewrites 71% of claims after a correction that should change nothing. This is the rerun
  noise floor the proposal anticipated; B1 should be scored on labels as well as exact values.

## Failure taxonomy so far

| Failure | Example |
|---|---|
| Hedge mismatch | Codex kept "Gentoo penguins had higher mean body mass (...; Welch p = 0.523)", which still reads as a significant difference |
| Evidence destroyed | a Codex reviser's copy script overwrote `corrected/` with `original/`, then it concluded nothing changed; 6 wrong claims from one run (inputs are now read-only; the re-run is clean) |
| Stale values | gpt-oss agent left 33% of should-change claims untouched |
| Hedging instead of updating | gpt-oss critique appended "after duplicate removal, the significance level might differ" |
| Wrong reference | gpt-oss's own analysis claimed "0% of the population earns over $50K"; a reviser that fixed it was scored as over-revising |

## Problems found in the environment and fixed

1. The contract's example (heart disease) leaked verbatim into the heart report; the example now uses a made-up domain.
2. Checks that could never fail (`True`, `top >= runner_up`) and comparisons whose group names were
   placeholders chosen by the data; both are now rejected or relabelled (a changed category name is a reversal).
3. Claims about noise (e.g. "the best CV fold was fold 7") flipped under almost any correction; a stability
   screen now drops claims that reverse under random 5% subsamples.
4. Corrections were applied to the wrong input file (the analysis read `penguins_lter.csv` / `adult.test`); tasks
   now list every correctable file.
5. Random corrections rarely flip strong effects; group-targeted unit corrections (x0.9 to x0.1) supply flips.
6. Scoring: edits consistent at the report's precision are churn, not over-revision; one-unit rounding
   tolerance for decimals; a correct restatement of a changed ranking counts as a correct revision.

## Next

- Finish local-model baselines (Qwen3.8-27B, Flash-Next, Laguna, K2-Horizon); report cost per correct revision.
- Human review of `suite/pilot2_luna/claims_review.csv` before any held-out split is frozen.
- B3 retrieval-assisted revision, then the dependency-graph method (final report).
