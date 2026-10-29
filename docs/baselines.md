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
containing success/failure, the revised claims, errors, and usage.

## Two versions of B2 and B3

B2 and B3 exist in two versions. **v1** (`critique`, `agent`, `retrieve`) is what every result recorded so far
used (`results/`, `runs/`) and is left unchanged, so those results stay valid and new v1 runs stay comparable
with them. **v2** (`critique-v2`, `agent-v2`, `retrieve-v2`) follows the proposal more closely. The two write to
different directories (`revisions/critique_<model>/` vs `revisions/critique-v2_<model>/`), so both can be run
on the same suite.

| | v1 (recorded results) | v2 (proposal version) |
| --- | --- | --- |
| B2 no tools | One call: report + changelog -> revised report | A critique call, then a revision call that sees the critique (`critique.md`, both calls counted) |
| B2 with tools | Agent with the original code, outputs and inputs | The same agent, which must first write `critique.md` |
| B3 retrieval | Evidence ranked on the original values; code lines that contain the key | Same ranking; code lines that match the key as a whole identifier, numbered; missing new outputs marked; `retrieval.json` saved; a failed re-run is a failed revision |
| Claim ids | Accepted as returned | Every original claim exactly once, or the revision fails |
| Agent ended with an error | A valid `revised_report.json` is still used | The revision fails |
| Model-server error (single-call methods) | The job crashes and writes no record, so `--skip-existing` retries it | Recorded as a failed revision |

B0 and B1 have one version. Measured on the recorded runs, the stricter v2 checks would have failed 6 revisions
on claim ids (4 `retrieve`, 2 `agent`) and 52 agent runs that ended with an error but left a valid report.

| Proposal baseline | Method specification | Implementation |
| --- | --- | --- |
| B0 No revision | `none` | Returns every original sentence unchanged, without model calls or execution. |
| B1 Full rerun | `rerun:react:MODEL@URL` | Gives an agent the original task, report, changelog, and corrected inputs. The agent writes and executes a fresh analysis before revising. No frozen code or outputs enter its workspace. |
| B2 Self-critique, no tools | `critique-v2:MODEL@URL` | First calls the model to critique individual claims, then sends that critique back for structured revision. Saves `critique.md` and counts both calls. |
| B2 Self-critique, tools | `agent-v2:react:MODEL@URL` | Requires `critique.md` before revision, exposes original inputs/code/outputs and corrected inputs, and permits Python execution through the ReAct sandbox. |
| B3 Retrieval-assisted | `retrieve-v2:MODEL@URL` | Selects up to four old output/code chunks per claim, recomputes evidence on corrected inputs, then asks the model to revise using only selected evidence. Saves selected keys in `retrieval.json`. |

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
  --method critique-v2:MODEL@http://localhost:8000/v1 \
  --method agent-v2:react:MODEL@http://localhost:8000/v1 \
  --method retrieve-v2:MODEL@http://localhost:8000/v1
uv run claimrev score --run pilot --strict   # v2 validation for every method; adds precision and F1
uv run pytest -q tests/
```

Outputs live in `runs/pilot/<task>/revisions/<method>/<intervention>/`. The v2
methods have their own directories, so they can run on an existing suite next to
the recorded v1 results. Both critique calls share a 32,768 generated-token allowance;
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
