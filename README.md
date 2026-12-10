# Claims That Survive Evidence Interventions

CMSC 848N (Fall 2026) course project — Muhammad Islam, Jenna Russell, Aditya Sarkar.

When a data-analysis agent's input data is corrected, which sentences in its report should change, and
which should stay? This repo builds a suite of controlled data corrections over DataSciBench analyses and
compares ways for an agent to revise its report. The proposal is in [`proposal/`](proposal/proposal.pdf).

## Pipeline

```
analyze    agent does the DataSciBench task + writes analysis.py, results.json, report.json
           -> we re-run analysis.py twice in a fresh, network-isolated dir; keep claims whose
              template renders and whose check is true; freeze code/results/report
intervene  generate candidate corrections (drop records, dedup a segment, drop extremes, unit fixes,
           relabels, null edits to unused columns), apply each as a line-level patch, re-run the frozen
           analysis, and label every claim automatically (keep / update / reverse);
           select a balanced set per task (1 null, 2 numbers-only, 3 flips)
revise     run revision methods on each selected correction
score      claim-level recall, over-revision, stale rate, accuracy, tokens
```

A claim is a sentence template over `results.json` plus an executable check, e.g.

```json
{"id": "C2", "type": "significance",
 "template": "The difference is significant (Welch t-test, p = {chol_ttest_p:.3f}).",
 "cites": ["chol_ttest_p"], "check": "r['chol_ttest_p'] < 0.05"}
```

Gold labels: check false on corrected data → `reverse`; rendered sentence changes → `update`; else `keep`.
Judgment claims are `keep` if everything they cite is kept, otherwise `pending` (needs a human label).

**Important design note (gold vs. what methods see).** Templates and checks define the gold standard and
are hidden from revision methods. Methods see only the rendered report, the changelog, and (for tool-using
methods) the original `analysis.py`, `results.json`, and input files. Our dependency-graph method must
therefore build its own claim→result links; if it reused the gold templates it would be scored against
itself. Before the evaluation freeze, a human should verify each gold template and check.

## Setup

```bash
uv sync                                   # harness + analysis sandbox (pandas<3, scipy, sklearn, ...)
git clone --depth 1 https://github.com/THUDM/DataSciBench external/DataSciBench   # prompts only
uv run pytest -q tests                    # restricts discovery to tests/ (avoids external/DataSciBench)
```

Local models are served with vLLM in a separate venv (vLLM pins its own torch). On CUDA 12.x drivers,
install the cu129 wheel:

```bash
uv venv --python 3.12 .venv-vllm
VIRTUAL_ENV=.venv-vllm uv pip install --torch-backend=cu129 \
  "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.30.0/vllm-0.30.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" ninja
scripts/serve_vllm.sh qwen3.8-27b 0 8000      # preset, GPU list, port
scripts/serve_vllm.sh gpt-oss-20b 1 8001
```

Input data is rebuilt from public sources on first use (`claimrev/data_sources.py`); DataSciBench's own
data bundle on Hugging Face is gated and not needed for the pilot.

## Running

See [the baseline implementation guide](docs/baselines.md) for B0–B3, method
specifications, evidence access, output files, and tests. B2 and B3 come in two versions: `critique`, `agent`
and `retrieve` (used for every recorded result) and `critique-v2`, `agent-v2` and `retrieve-v2` (the proposal
versions).

```bash
uv run claimrev analyze   --run pilot --agent react:qwen3.8-27b@http://localhost:8000/v1
uv run claimrev intervene --run pilot
uv run claimrev revise    --run pilot --method none \
    --method critique:qwen3.8-27b@http://localhost:8000/v1 \
    --method agent:react:qwen3.8-27b@http://localhost:8000/v1 \
    --method rerun:react:qwen3.8-27b@http://localhost:8000/v1
uv run claimrev score     --run pilot
```

Outputs go to `runs/<run>/<task>/` (set `CLAIMREV_RUNS` to move them).

### Models

All local models are served in BF16 (no FP8 or other quantized checkpoints). Chosen on 2026-09-27 for agentic
capability among open-weight models that fit one 8×H100 node in BF16 (AA = Artificial Analysis, independent;
V = vendor-reported):

| Preset | Model | Params (active) | GPUs | Evidence |
|---|---|---|---|---|
| `qwen3.8-flash-next` | Qwen/Qwen3.8-Flash-Next | 180B MoE (6B) | 8 | AA intelligence 39.8, Terminal-Bench 2.1 86.1; V SWE-bench Pro 62.5 |
| `qwen3.8-27b` | Qwen/Qwen3.8-27B | 27.8B dense | 1–2 | AA 33.7, TB2.1 79.8; V SWE-bench Pro 61.7 |
| `laguna-s-2.1` | poolside/Laguna-S-2.1 | 118B MoE (8B) | 4 | V only: TB2.1 70.2, SWE-bench Pro 59.4 |
| `k2-horizon-36b` | IFM/K2-Horizon-MoVA-36B-A4B | 37B MoE (~4B) | 2 | AA 25.3, TB2.1 56.6 |

**Lineup used going forward (decided 2026-09-27):** Codex `gpt-6-luna` (API reference), Qwen3.8-27B (main open
model), Laguna-S-2.1 and K2-Horizon (second and third families). Qwen3.8-Flash-Next and gpt-oss-20b were run in
the pilot only: Flash-Next was no better than Qwen3.8-27B on this task and needs the whole node.

Excluded: natively FP8/FP4 releases (MiniMax-M2.7, Mistral Small 4, DeepSeek-V4-Flash, Devstral 2) and models
too large for 640 GB in BF16 (GLM-5.2, Kimi K3, DeepSeek-V4-Pro). gpt-oss-20b was used only for early pilots.

### Agents

| Spec | Agent |
|---|---|
| `react:<model>@<url>` | our minimal ReAct loop over a local vLLM server (list/read/write files, run Python in the sandbox) |
| `claude:<model>` | Claude Code CLI (`claude -p`), e.g. `claude:sonnet` — uses your subscription |
| `codex:<model>[:<effort>]` | Codex CLI (`codex exec`), user config ignored for reproducibility |
| `codex-local:<model>@<url>` | Codex CLI scaffold driving a local vLLM model |

Codex runs use `gpt-6-luna` at high effort by default in our experiments (`codex:gpt-6-luna:high`), not
the top-tier model. Newer models only appear after updating the CLI (`npm install -g @openai/codex@latest`)
and deleting `~/.codex/models_cache.json`. Codex is run with the user config ignored, approval policy
`never`, and the `workspace-write` sandbox. Claude Code needs a one-time `claude` → `/login` on the machine.

Scaffold × model combinations (our loop vs. Codex, each with a local or frontier model) separate the effect
of the agent harness from the effect of the model. CLI agents cannot be network-isolated, so their
`analysis.py` is always re-executed in the isolated sandbox before anything is frozen.

## Recorded Results and Reproducibility

- **Result summaries:** [`results/pilot.md`](results/pilot.md) (Sep 27, development split), [`results/rq_summary.md`](results/rq_summary.md) (Sep 28, RQ1–RQ5 on the development split), and [`results/summary.md`](results/summary.md) (Oct 24, archived from branch `wip/2026-11-17-sailor-cmsc848n-claims`, adding Suites A and B).
- **Lost run outputs:** Raw per-run outputs under `runs/` were lost when the September 8×H100 machine was decommissioned on 2026-11-17. Recorded numbers therefore remain on v1 baselines, lenient validation, and one seed, and cannot be re-scored with `claimrev score --strict`.
- **Preserved suite exports & importer:** Frozen analyses, patches, and gold labels for the 4-task development split live in [`suite/pilot2_luna/`](suite/pilot2_luna/). The 41-task Suite A (`suite/dsb_luna/`) and Suite B (`suite/dsb_luna_more/`) exports are preserved on branch `wip/2026-11-17-sailor-cmsc848n-claims`. Use `uv run claimrev import --run pilot2_luna` to rebuild `runs/` from `suite/` and re-derive gold labels.
- **Zaratan (UMD HPC):** The repository is synced at `/scratch/zt1/project/cmsc848n/user/jennarus/cmsc848n-claims` (`source ../env.sh` before `uv run pytest -q tests`). As of 2026-12-04, the `cmsc848n-class` allocation is exhausted (100/100 kSU used) and `scavenger` QoS is refused on GPU partitions, so new runs use the offline/CLI bridge (`<model>@offline:<dir>` + `scripts/offline_llm_claude.py`) rather than local vLLM GPUs.

## Status

Current state, decisions, results and next steps are in [STATUS.md](STATUS.md).

- [x] Sandbox, safe check evaluator, line-level data patching, gold labeling, scoring (unit-tested)
- [x] Pilot tasks: heart (human_9), penguins (human_11), adult (human_12), pima (csv_excel_32)
- [x] Larger development suites: Suite A (`dsb_luna`, 16 tasks) and Suite B (`dsb_luna_more`, 25 tasks) on snapshot branch
- [x] Baselines: B0 `none`, B1 `rerun`, B2a `critique`, B2b `agent`, B3 `retrieve`, no-trace agent
- [x] v2 (proposal) baselines `critique-v2`, `agent-v2`, `retrieve-v2`; revision F1 and `score --strict` (implemented & unit-tested; not yet run)
- [x] Dependency-graph method (with and without code) and ablations (shuffled links, no checks, re-execution only)
- [x] Hard-setting implementations: stale/buried scripts (`claimrev/ladder.py`), no named outputs (`claimrev/noexport.py`), simultaneous corrections (`claimrev/stages/combos.py`)
- [ ] Re-execution & link dose-response (oracle → compiled → shuffled) across all hard settings
- [ ] v2 baselines run with `score --strict` and three seeds
- [ ] Human verification of gold templates/checks; judgment-claim labels (Cohen's κ)
- [ ] True held-out split on a second benchmark (QRData or BLADE) and real errata / human-written changelogs
