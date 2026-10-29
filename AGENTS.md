# Notes for coding agents

Read [STATUS.md](STATUS.md) first. It covers the project's current state, the team's decisions, results so far, the
prioritized open work, and the exact commands to run. The README covers setup; [docs/baselines.md](docs/baselines.md)
describes the v1 and v2 baselines.

Rules that are easy to miss:

- Use the v2 baselines (`critique-v2`, `agent-v2`, `retrieve-v2`) for new runs, and score with
  `uv run claimrev score --run <run> --strict`.
- Do not open revision results on any `dsb_*` run before the evaluation freeze (Nov 10); those tasks are the held-out
  split.
- Never commit `runs/`. Record finished work in `results/*.md` and update STATUS.md in the same commit.
- On Zaratan, charge jobs to `cmsc848n-class` and ask before using more than one A100 (see STATUS.md).
