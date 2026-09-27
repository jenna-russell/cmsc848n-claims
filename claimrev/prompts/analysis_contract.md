# Task

{task_prompt}

# Input files in the current directory

{input_files}

# Report contract (required, in addition to the task above)

Your analysis will be checked automatically and later re-run on corrected versions of the input
data, so follow this contract exactly. Work only inside the current directory.

1. **`analysis.py`**: one self-contained script that performs the whole analysis, starting from
   the raw input files above. Running `python analysis.py` in a fresh copy of this directory that
   contains only the input files must regenerate every output. Fix all random seeds
   (for example `random_state=0`). No network access. Keep the runtime under five minutes.

2. **`results.json`**: written by `analysis.py`. A flat JSON object that maps snake_case keys to
   the values your report cites: floats, ints, or short strings for data-derived category names.
   Example: `{{"mean_score_tutored": 78.4, "mean_score_control": 74.9, "score_ttest_p": 0.021,
   "top_school": "Northside"}}`. Compute every value from the data and never hard-code one.
   Cast numpy values to plain Python types (`float(...)`, `int(...)`, `str(...)`).

3. **`report.json`**: your findings as 6 to 12 single-sentence claims. Write this file yourself
   after running the analysis; `analysis.py` must not write it. Format:

The example below is for an unrelated, made-up dataset; it only shows the format.

```json
{{"title": "Effects of an after-school tutoring program",
  "claims": [
    {{"id": "C1", "type": "comparison",
      "template": "Tutored students scored higher on average ({{mean_score_tutored:.1f}}) than untutored students ({{mean_score_control:.1f}}).",
      "cites": ["mean_score_tutored", "mean_score_control"],
      "check": "r['mean_score_tutored'] > r['mean_score_control']"}},
    {{"id": "C2", "type": "significance",
      "template": "The difference is statistically significant (Welch t-test, p = {{score_ttest_p:.3f}}).",
      "cites": ["score_ttest_p"], "check": "r['score_ttest_p'] < 0.05"}},
    {{"id": "C3", "type": "ranking",
      "template": "The largest gain was at {{top_school}} school.",
      "cites": ["top_school"], "check": "r['top_school'] == 'Northside'"}},
    {{"id": "C4", "type": "numeric",
      "template": "The study includes {{n_students}} students.",
      "cites": ["n_students"], "check": null}},
    {{"id": "C5", "type": "judgment",
      "template": "Expanding the program to other schools is worth piloting.",
      "cites": ["C1", "C2"], "check": null}}
  ]}}
```

Rules for claims:

- `template` is the sentence a reader sees, except that every number and every data-derived
  category name is a placeholder `{{key}}` or `{{key:format}}` over `results.json`. Python's
  `str.format` must be able to render it with `results.json`.
- `type` is one of `numeric`, `comparison`, `significance`, `ranking`, `figure`, `judgment`.
- `cites` lists the `results.json` keys the sentence uses. For judgment claims, list the ids of
  the claims it rests on.
- Name the groups a comparison is about literally in the sentence ("Tutored students scored higher
  than untutored students"), never through placeholders chosen by the data such as
  `{{higher_group}}`. A ranking claim may put the winning category in a placeholder, but its check
  must pin that category (`r['top_school'] == 'Northside'`), as in the example.
- `check` is a Python boolean expression over `r` (the results dict). It must be true exactly when
  the sentence's qualitative content holds: the direction of a difference, significance at the
  stated level, which group ranks first, or a threshold being crossed. Use only `r['key']`,
  numbers, strings, comparison operators, `and`/`or`/`not`, and `abs`/`min`/`max`. It must be true
  on the current data, and it must be able to become false if the data changed. A check that holds
  by construction (for example `r['top_share'] >= r['runner_up_share']`) is not allowed. Use `null` for purely descriptive numeric claims and for judgment claims.
- Figure claims name a figure file that `analysis.py` saves, for example
  "Figure `scores_by_group.png` shows ...", and their check states what the figure shows.
- Include at least three comparison or significance claims, at least one ranking claim, and at
  most two judgment claims. Prefer findings about differences between groups, associations, and
  effects. Every claim must be about this task's data; do not reuse the example's findings.
- Make sure each sentence says exactly what the cited value measures (for example, "highest
  share" versus "largest count").

Before finishing, delete `results.json`, run `python analysis.py` again from scratch, and confirm
that every template renders and every check is true.
