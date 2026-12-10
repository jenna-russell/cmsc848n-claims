# Held-out evaluation (run `heldout_claude`, 2026-12-10)

24 analyses (13 BLADE, 11 QRData) defined by `scripts/make_heldout_tasks.py`, 123 corrections (13 null, 48 numbers-only,
62 flip) selected from 958 candidates, 1,131 labelled claim instances (315 keep, 730 update, 86 reverse). Analyst and
revisers are Claude Sonnet 5.5 (`claude-sonnet-5-5`) through the Claude Code CLI, run on UMIACS Nexus with
`CLAIMREV_NO_SCOPE=1`. Baselines are the as-run ones (`critique`, `agent`, `retrieve`), lenient scoring, one run per cell.

Dropped before any revision was scored: `qrdata_pm25_2011_durham` (the analyst wrote no `analysis.py`) and
`blade_conversation` (CSV records span lines, which the line-level patcher cannot edit).

A first round of agent runs allowed the Claude agent only `python` and `ls` in the shell; 272 of 388 runs wrote no
revision because other commands were refused. All agent runs from that round were deleted and rerun with the allow-list
and environment note now in `claimrev/agents/cli_agents.py`.

Commands (per task, see STATUS.md for the Slurm wrappers):

```
uv run claimrev analyze   --run heldout_claude --tasks-file configs/heldout_tasks.json --agent claude:sonnet
uv run claimrev intervene --run heldout_claude --tasks <task>
uv run claimrev revise    --run heldout_claude --tasks <task> [--changelog vague|silent] --method ...
uv run python scripts/heldout_report.py --run heldout_claude --tasks <24 ids> --reference reexec_sonnet[__cl-vague|__cl-silent]
```

Intervals are 95% percentile intervals from 10,000 resamples of corrections; the last two columns are paired
differences against re-execution only in the same changelog setting. Numbers are also in `results/heldout.json`.

## Standard changelog

| setting | corrections | claims | acc [95% CI] | F1 [95% CI] | recall | prec | over-rev | fail | tok/fix | dF1 vs ref [95% CI] | dAcc vs ref [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| agent_claude_sonnet | 123 | 1131 | 0.965 [0.951, 0.977] | 0.952 [0.933, 0.968] | 0.952 | 0.951 | 0.003 | 0.000 | 578 | -0.002 [-0.016, +0.010] | -0.001 [-0.011, +0.009] |
| critique_sonnet | 123 | 1131 | 0.310 [0.257, 0.366] | 0.095 [0.071, 0.121] | 0.094 | 0.095 | 0.130 | 0.000 | 2849 | -0.859 [-0.885, -0.831] | -0.655 [-0.705, -0.600] |
| depgraph-shuffle_sonnet | 123 | 1131 | 0.190 [0.170, 0.211] | 0.126 [0.103, 0.151] | 0.142 | 0.114 | 0.686 | 0.000 | 2137 | -0.828 [-0.858, -0.796] | -0.775 [-0.801, -0.749] |
| depgraph_sonnet | 123 | 1131 | 0.950 [0.935, 0.965] | 0.955 [0.940, 0.968] | 0.934 | 0.977 | 0.006 | 0.000 | 302 | +0.001 [-0.017, +0.018] | -0.015 [-0.033, +0.002] |
| none | 123 | 1131 | 0.279 [0.223, 0.336] | 0.000 [0.000, 0.000] | 0.000 | - | 0.000 | 0.000 | - | -0.954 [-0.969, -0.938] | -0.687 [-0.741, -0.631] |
| notrace_claude_sonnet | 123 | 1131 | 0.873 [0.840, 0.903] | 0.828 [0.787, 0.867] | 0.828 | 0.828 | 0.013 | 0.000 | 879 | -0.126 [-0.166, -0.088] | -0.093 [-0.124, -0.064] |
| reexec_sonnet | 123 | 1131 | 0.966 [0.952, 0.977] | 0.954 [0.937, 0.969] | 0.955 | 0.953 | 0.006 | 0.000 | 236 | - | - |
| rerun_claude_sonnet | 123 | 1131 | 0.808 [0.769, 0.845] | 0.745 [0.695, 0.793] | 0.746 | 0.744 | 0.032 | 0.000 | 827 | -0.209 [-0.258, -0.161] | -0.157 [-0.196, -0.120] |
| retrieve_sonnet | 123 | 1131 | 0.935 [0.916, 0.954] | 0.912 [0.886, 0.938] | 0.913 | 0.912 | 0.006 | 0.000 | 247 | -0.042 [-0.066, -0.020] | -0.030 [-0.048, -0.014] |

## Vague changelog (names only the corrected file)

| setting | corrections | claims | acc [95% CI] | F1 [95% CI] | recall | prec | over-rev | fail | tok/fix | dF1 vs ref [95% CI] | dAcc vs ref [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| agent_claude_sonnet__cl-vague | 123 | 1131 | 0.963 [0.949, 0.976] | 0.950 [0.931, 0.967] | 0.950 | 0.950 | 0.003 | 0.000 | 578 | +0.008 [-0.004, +0.022] | +0.007 [-0.003, +0.017] |
| depgraph_sonnet__cl-vague | 123 | 1131 | 0.948 [0.931, 0.962] | 0.952 [0.936, 0.965] | 0.930 | 0.974 | 0.006 | 0.000 | 309 | +0.010 [-0.009, +0.030] | -0.008 [-0.026, +0.010] |
| reexec_sonnet__cl-vague | 123 | 1131 | 0.956 [0.941, 0.970] | 0.941 [0.921, 0.959] | 0.944 | 0.939 | 0.013 | 0.000 | 221 | - | - |

## No changelog

| setting | corrections | claims | acc [95% CI] | F1 [95% CI] | recall | prec | over-rev | fail | tok/fix | dF1 vs ref [95% CI] | dAcc vs ref [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| agent_claude_sonnet__cl-silent | 123 | 1131 | 0.962 [0.947, 0.975] | 0.948 [0.928, 0.966] | 0.949 | 0.947 | 0.003 | 0.000 | 580 | +0.015 [-0.001, +0.029] | +0.012 [+0.001, +0.024] |
| depgraph_sonnet__cl-silent | 123 | 1131 | 0.951 [0.937, 0.965] | 0.957 [0.944, 0.968] | 0.935 | 0.979 | 0.006 | 0.000 | 308 | +0.023 [+0.003, +0.044] | +0.002 [-0.017, +0.020] |
| reexec_sonnet__cl-silent | 123 | 1131 | 0.950 [0.934, 0.964] | 0.933 [0.913, 0.952] | 0.935 | 0.932 | 0.013 | 0.000 | 215 | - | - |

## Reading

- The development pattern repeats: self-critique F1 0.09, methods that re-run the code 0.91-0.95, without the code 0.75-0.83.
- Dependency graph minus re-execution only: +0.00 F1 [-0.02, +0.02] standard, +0.01 [-0.01, +0.03] vague,
  +0.02 [+0.00, +0.04] with no changelog (higher precision; accuracy difference +0.00 [-0.02, +0.02]).
- Claude is both analyst and reviser; no label is human-verified.
