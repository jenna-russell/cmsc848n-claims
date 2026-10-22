# Results by research question (in progress, 2026-09-28)

Development split only (4 DataSciBench tasks). Reference suite = Codex gpt-6-luna analyses, 23 corrections,
172 claim judgments; Qwen/Laguna/K2 = Qwen3.8-27B, Laguna-S-2.1, K2-Horizon-36B served locally in BF16.
Regenerate with `claimrev score --run pilot2_luna [--by-depth]` and `claimrev score-rounds --run pilot2_luna`.
Still running: RQ1 on the other four suites, the reasoning-budget sweep, and seeds 1-2.

## RQ1 + RQ2 + RQ3: single corrections (reference suite, accuracy / output tokens per correct fix)

| Setting | Method | Qwen | Laguna | K2 |
|---|---|---|---|---|
| no revision | B0 none | 0.53 | 0.53 | 0.53 |
| no tools | B2a self-critique | 0.53 | 0.57 | 0.53 |
| **with code** | B2b tool-using agent | 1.00 / 3.7k | 1.00 / 7.3k | 0.99 / 3.3k |
|  | B3 retrieval (re-run + per-claim evidence) | 0.99 / 1.3k | 0.98 / 0.2k | 0.99 / 0.7k |
|  | RQ2 dependency graph | 0.99 / 2.9k | 0.98 / 1.0k | 0.99 / 1.9k |
|  | RQ3 re-execution only (no links) | 0.99 / 1.4k | 0.95 / 0.6k | 0.99 / 0.9k |
|  | RQ3 no checks | 0.99 | 0.93 | 0.99 |
|  | RQ3 shuffled links | 0.18 | 0.22 | 0.17 |
| **without code** | no-trace agent | 0.89 / 11.1k | 0.78 / 30.0k | 0.78 / 16.5k |
|  | RQ2 no-trace dependency graph (compile once) | 0.81 / 1.9k | 0.84 / 0.1k | 0.78 / 1.0k |
|  | B1 redo from scratch | 0.88 / 12.9k | 0.75 / 53.5k | 0.76 / 17.4k |

Codex gpt-6-luna (B2b agent, API): 0.99 / 0.7k.

- With the analysis code, every method that re-runs it is at ceiling; the cheapest wins (retrieval, re-execution).
  The links carry the dependency-graph method's decisions (shuffling them collapses it to ~0.2), but they add no
  accuracy over simply re-running the analysis and showing the model old and new outputs.
- Without the code, the no-trace dependency graph is 5-25x cheaper per fix than the no-trace agent but not more
  accurate (Qwen 0.81 vs 0.89; K2 tie; Laguna 0.84 vs 0.78). For Laguna and K2, 22-26% of its runs fail
  because the compile agent does not finish; failures count as an unchanged report.

## RQ4: accuracy by dependency depth (reference suite, no-trace settings)

| Method | depth 1 | depth 2 | depth 3 (model outputs) |
|---|---|---|---|
| no-trace agent (Qwen / Laguna / K2) | 1.00 / 0.88 / 0.88 | 0.90 / 0.76 / 0.79 | 0.69 / 0.70 / 0.57 |
| no-trace dependency graph | 1.00 / 1.00 / 0.93 | 0.79 / 0.81 / 0.79 | 0.57 / 0.65 / 0.52 |
| B1 redo from scratch | 0.90 / 0.73 / 0.73 | 0.93 / 0.78 / 0.81 | 0.57 / 0.65 / 0.57 |
| B2a self-critique | 0.67 / 0.71 / 0.73 | 0.54 / 0.50 / 0.48 | 0.31 / 0.61 / 0.39 |

H4 holds wherever the analysis code is unavailable: accuracy falls with depth for every method and model, and
recall on depth-3 claims (clusters, CV scores, model outputs) is 0.00-0.33. With the code, accuracy is flat
across depths. Depth labels are LLM-annotated lineage paths (first pass; to be human-checked).

## RQ5: multi-round corrections (state accuracy after rounds 1/2/3; order disagreement; round-trip residue)

| Method | Qwen | Laguna | K2 |
|---|---|---|---|
| B2b agent (with code) | 0.90/0.93/0.93; 0.03; 0.00 | 0.94/0.96/0.96; 0.06; 0.00 | 0.90/0.93/0.93; 0.04; 0.00 |
| dependency graph | 0.90/0.93/0.93; 0.04; 0.00 | 0.90/0.90/0.90; 0.06; 0.04 | 0.90/0.93/0.93; 0.07; 0.04 |
| re-execution only | 0.90/0.93/0.93; 0.00; 0.00 | 0.90/0.90/0.90; 0.10; 0.03 | 0.94/0.96/0.96; 0.07; 0.00 |
| no-trace agent | 0.86/0.86/0.77; 0.21; 0.17 | 0.69/0.54/0.52; 0.03; 0.04 | 0.72/0.69/0.63; 0.28; 0.35 |
| no-trace dependency graph | running | 0.68/0.68/0.64; 0.33; 0.07 | running |
| B2a self-critique | 0.58/0.23/0.23; 0.79; 0.04 | 0.55/0.23/0.19; 0.54; 0.29 | 0.55/0.23/0.23; 0.80; 0.18 |

H5 holds for the methods without code: self-critique collapses after the first round (about 0.57 -> 0.22) and
its final report depends on correction order for 54-80% of claims; the no-trace agent drifts (Qwen 0.86 -> 0.77,
Laguna 0.69 -> 0.52) and leaves residue after a round trip (up to 35%). Methods that re-run the code stay flat and
return to the original report after a round trip. The no-trace dependency graph drifts less than the no-trace
agent for Laguna (0.68 -> 0.64 vs 0.69 -> 0.52).

State accuracy is judged from each claim's current text against the analysis re-run on that round's data (labels
are relative to the previous round's report, so they cannot define state).

## Caveats

- One reference analysis per task, four tasks; no held-out split yet; single seed except where noted.
- Gold labels come from the analyst's claim templates and checks; human review (`suite/pilot2_luna/claims_review.csv`)
  and judgment-claim labels are still pending.
- The ReAct harness is minimal (no persistent kernel, no context compaction); it likely understates Laguna, whose
  agentic runs fail most often.
