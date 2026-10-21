# Proposal baselines

The experiment asks: after correcting input data, which report sentences should
change? A **claim** is one original sentence, identified by `C1`, `C2`, etc. Each
method returns one `keep`, `update`, `reverse`, or `caveat` decision per claim,
with the complete revised sentence and a rationale.

## How the pieces connect

`claimrev/stages/revise.py` is the entry point. `context_for()` loads the rendered
original report, changelog, input files, original script, and original outputs
into `RevisionContext`. It does **not** pass gold labels, templates, or checks to
methods. `revise()` dispatches a method specification and writes `record.json`
containing success/failure, the revised claims, errors, and usage. Missing,
duplicate, and unknown claim IDs fail validation.

| Proposal baseline | Method specification | Implementation |
| --- | --- | --- |
| B0 No revision | `none` | Returns every original sentence unchanged, without model calls or execution. |
| B1 Full rerun | `rerun:react:MODEL@URL` | Gives an agent the original task, report, changelog, and corrected inputs. The agent writes and executes a fresh analysis before revising. No frozen code or outputs enter its workspace. |
| B2 Self-critique, no tools | `critique:MODEL@URL` | First calls the model to critique individual claims, then sends that critique back for structured revision. Saves `critique.md` and counts both calls. |
| B2 Self-critique, tools | `agent:react:MODEL@URL` | Requires `critique.md` before revision, exposes original inputs/code/outputs and corrected inputs, and permits Python execution through the ReAct sandbox. |
| B3 Retrieval-assisted | `retrieve:MODEL@URL` | Selects up to four old output/code chunks per claim, recomputes evidence on corrected inputs, then asks the model to revise using only selected evidence. Saves selected keys in `retrieval.json`. |

For tool-based methods, `work/original/` and `work/corrected/` preserve nested
input paths and are read-only. Agent transcripts are stored beside `record.json`.
B1 and tool-based B2 share the existing agent implementation in `claimrev/agents/`.
The ReAct loop observes actual execution and output-validation failures and may
repair its work. This is the Reflexion adaptation: self-feedback and visible tool
errors only, with no feedback from gold labels or reference checks. The no-tools
variant has only its own critique and the changelog; it cannot verify new numbers.

## Retrieval and execution choices

`claimrev/retrieval.py` ranks old outputs by matching reported numbers (including
percentages), key-word overlap, and categorical text. Ties are deterministic.
Each selected key includes up to three matching code lines with line numbers.
Ranking happens **before** corrected execution, so new values cannot influence
selection. Missing new keys are marked explicitly; execution failure produces a
failed record without a model call.

This is a lightweight RARR-style adaptation, not a reproduction of RARR. The
complete frozen script is rerun once to recompute retrieved chunks safely:
individual lines may depend on imports, intermediate variables, or earlier code.
Only retrieved outputs reach the reviser. There is no runtime lineage tracer or
independently executable chunk store in this repository.

## Run and test

Install Python 3.12 dependencies with `uv sync`. First create a run using the
README's `analyze` and `intervene` commands and start a model server. Then:

```bash
uv run claimrev revise --run pilot \
  --method none \
  --method rerun:react:MODEL@http://localhost:8000/v1 \
  --method critique:MODEL@http://localhost:8000/v1 \
  --method agent:react:MODEL@http://localhost:8000/v1 \
  --method retrieve:MODEL@http://localhost:8000/v1
uv run claimrev score --run pilot
uv run pytest -q
```

Outputs live in `runs/pilot/<task>/revisions/<method>/<intervention>/`. Use a new
run name when comparing with older results: existing revision records may be
skipped by the CLI. Both critique calls share a 32,768 generated-token allowance;
agent methods retain their existing turn/token limits. Usage is recorded, but
this implementation does not enforce the proposal's experiment-wide matched
wall-clock/token budget across all methods. Set and audit experiment budgets
before evaluation.

`tests/test_baselines.py` uses deterministic model and agent doubles to test
orchestration, information boundaries, critique sequencing, usage accounting,
retrieval ranking, and malformed or failed outputs. Tests require no model server
or benchmark downloads; they do not measure model quality. The full suite also
tests gold labeling, scoring, table patches, and validation. Two retrieval
integration tests execute real scripts in the network-isolated sandbox. Those
tests and the existing sandbox tests need Linux user namespaces and access to
systemd user scopes; run outside a surrounding sandbox that blocks the user bus.
The process-limit integration test probes cgroup delegation and skips explicitly
on cgroup v1 hosts where user scopes cannot enforce `TasksMax`. A unit test still
verifies that sandbox commands request process limits and namespace isolation.
