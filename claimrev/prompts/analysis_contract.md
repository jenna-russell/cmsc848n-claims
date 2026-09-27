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
   Example: `{{"mean_chol_disease": 251.09, "mean_chol_no_disease": 242.23, "chol_ttest_p": 0.013,
   "top_cp_group": "asymptomatic"}}`. Compute every value from the data and never hard-code one.
   Cast numpy values to plain Python types (`float(...)`, `int(...)`, `str(...)`).

3. **`report.json`**: your findings as 6 to 12 single-sentence claims. Write this file yourself
   after running the analysis; `analysis.py` must not write it. Format:

```json
{{"title": "Heart disease risk factors in the Cleveland cohort",
  "claims": [
    {{"id": "C1", "type": "comparison",
      "template": "Patients with heart disease have higher mean cholesterol ({{mean_chol_disease:.1f}} mg/dl) than patients without ({{mean_chol_no_disease:.1f}} mg/dl).",
      "cites": ["mean_chol_disease", "mean_chol_no_disease"],
      "check": "r['mean_chol_disease'] > r['mean_chol_no_disease']"}},
    {{"id": "C2", "type": "significance",
      "template": "The difference is statistically significant (Welch t-test, p = {{chol_ttest_p:.3f}}).",
      "cites": ["chol_ttest_p"], "check": "r['chol_ttest_p'] < 0.05"}},
    {{"id": "C3", "type": "ranking",
      "template": "Disease prevalence is highest among patients with {{top_cp_group}} chest pain.",
      "cites": ["top_cp_group"], "check": "r['top_cp_group'] == 'asymptomatic'"}},
    {{"id": "C4", "type": "numeric",
      "template": "The cleaned cohort contains {{n_patients}} patients.",
      "cites": ["n_patients"], "check": null}},
    {{"id": "C5", "type": "judgment",
      "template": "Cholesterol alone is a weak screening signal and should be combined with exercise testing.",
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
- `check` is a Python boolean expression over `r` (the results dict). It must be true exactly when
  the sentence's qualitative content holds: the direction of a difference, significance at the
  stated level, which group ranks first, or a threshold being crossed. Use only `r['key']`,
  numbers, strings, comparison operators, `and`/`or`/`not`, and `abs`/`min`/`max`. It must be true
  on the current data. Use `null` for purely descriptive numeric claims and for judgment claims.
- Figure claims name a figure file that `analysis.py` saves, for example
  "Figure `chol_by_target.png` shows ...", and their check states what the figure shows.
- Include at least three comparison or significance claims, at least one ranking claim, and at
  most two judgment claims. Prefer findings about differences between groups, associations, and
  effects.

Before finishing, delete `results.json`, run `python analysis.py` again from scratch, and confirm
that every template renders and every check is true.
