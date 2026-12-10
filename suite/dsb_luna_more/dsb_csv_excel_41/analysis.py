import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data.csv"


def main():
    data = pd.read_csv(INPUT)
    required = {"region", "height", "weight", "age", "salary"}
    absent = required.difference(data.columns)
    if absent:
        raise ValueError(f"Missing required columns: {sorted(absent)}")

    row_count = len(data)
    missing_count = data.isna().sum()
    proportions = missing_count / row_count if row_count else missing_count.astype(float)
    pd.DataFrame({
        "column": data.columns,
        "missing_count": [int(missing_count[c]) for c in data.columns],
        "row_count": [int(row_count)] * len(data.columns),
        "missing_proportion": [float(proportions[c]) for c in data.columns],
    }).to_csv(ROOT / "missing_values_proportion.csv", index=False)

    last_three = ["weight", "age", "salary"]
    selected_mask = data[last_three].notna().sum(axis=1) >= 2
    data.loc[selected_mask].to_csv(ROOT / "selected_rows.csv", index=False)

    # Fit an additive least-squares model on observed weights: height plus
    # region indicators. This uses both requested predictors and is deterministic.
    fit = data.loc[data["weight"].notna() & data["height"].notna() & data["region"].notna()]
    regions = sorted(data["region"].dropna().astype(str).unique())
    if fit.empty:
        raise ValueError("Cannot impute weight: no complete height/region/weight rows")
    height_center = float(fit["height"].mean())

    def design(frame):
        h = pd.to_numeric(frame["height"], errors="coerce").to_numpy(dtype=float)
        cols = [np.ones(len(frame)), h - height_center]
        for region in regions[1:]:
            cols.append((frame["region"].astype(str).to_numpy() == region).astype(float))
        return np.column_stack(cols)

    coefficients = np.linalg.lstsq(design(fit), fit["weight"].to_numpy(dtype=float), rcond=None)[0]
    updated = data.copy()
    missing_weight = updated["weight"].isna()
    if missing_weight.any():
        to_predict = updated.loc[missing_weight]
        if to_predict[["height", "region"]].isna().any().any():
            raise ValueError("Cannot impute weight when height or region is missing")
        updated.loc[missing_weight, "weight"] = design(to_predict) @ coefficients
    updated.to_csv(ROOT / "updated_data.csv", index=False)

    def observed_mean(column, region):
        vals = data.loc[(data["region"] == region) & data[column].notna(), column]
        return float(vals.mean())

    regions_present = sorted(data["region"].dropna().unique().tolist())
    salary_means = {str(r): observed_mean("salary", r) for r in regions_present}
    weight_means = {str(r): observed_mean("weight", r) for r in regions_present}
    height_means = {str(r): observed_mean("height", r) for r in regions_present}
    age_means = {str(r): observed_mean("age", r) for r in regions_present}

    top_salary_region = max(salary_means, key=salary_means.get)
    top_salary_mean = salary_means[top_salary_region]
    missing_prop_keys = {}
    for col in data.columns:
        key = f"missing_proportion_{str(col).lower()}"
        missing_prop_keys[key] = float(proportions[col])

    results = {
        "n_individuals": int(row_count),
        "n_rows_selected": int(selected_mask.sum()),
        "n_weight_imputed": int(missing_weight.sum()),
        "mean_salary_region_a": float(salary_means["A"]),
        "mean_salary_region_b": float(salary_means["B"]),
        "mean_observed_weight_region_c": float(weight_means["C"]),
        "mean_observed_weight_region_a": float(weight_means["A"]),
        "mean_height_region_a": float(height_means["A"]),
        "mean_height_region_c": float(height_means["C"]),
        "mean_age_region_b": float(age_means["B"]),
        "mean_age_region_c": float(age_means["C"]),
        "top_salary_region": str(top_salary_region),
        "top_salary_region_mean": float(top_salary_mean),
        "missing_proportion_weight": float(proportions["weight"]),
        "missing_proportion_salary": float(proportions["salary"]),
        **missing_prop_keys,
    }
    with (ROOT / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
