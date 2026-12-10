"""Preprocess the medical records and compute reproducible summary statistics."""

import json
from pathlib import Path

import pandas as pd
from scipy.stats import ttest_ind


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data.csv"
NUMERIC = ["Age", "BloodPressure", "Cholesterol"]


def main():
    raw = pd.read_csv(INPUT)
    required = {"PatientID", "Age", "BloodPressure", "Cholesterol", "Diagnosis"}
    missing_columns = required.difference(raw.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    # Impute each numeric column with its median, computed from observed values.
    imputed = raw.copy()
    for column in NUMERIC:
        imputed[column] = imputed[column].fillna(imputed[column].median())
    imputed.to_csv(ROOT / "missing_values_handled.csv", index=False)

    # Winsorize the two specified columns at their 5th and 95th percentiles.
    clipped = imputed.copy()
    for column in ["BloodPressure", "Cholesterol"]:
        lower = clipped[column].quantile(0.05)
        upper = clipped[column].quantile(0.95)
        clipped[column] = clipped[column].clip(lower=lower, upper=upper)
    clipped.to_csv(ROOT / "outliers_replaced.csv", index=False)

    # Z-score normalization uses the population standard deviation (ddof=0).
    normalized = clipped.copy()
    for column in NUMERIC:
        mean = normalized[column].mean()
        std = normalized[column].std(ddof=0)
        normalized[column] = (normalized[column] - mean) / std if std else 0.0
    normalized.to_csv(ROOT / "normalized_data.csv", index=False)

    # Encode nonmissing diagnosis labels in sorted order for stable integer codes.
    encoded = normalized.copy()
    labels = sorted(encoded["Diagnosis"].dropna().astype(str).unique().tolist())
    label_to_code = {label: code for code, label in enumerate(labels)}
    encoded["Diagnosis"] = encoded["Diagnosis"].map(
        lambda value: label_to_code[str(value)] if pd.notna(value) else pd.NA
    ).astype("Int64")
    encoded.to_csv(ROOT / "diagnosis_encoded.csv", index=False)

    final = encoded.copy()
    final["PatientID"] = final["PatientID"].astype("string")
    final.to_csv(ROOT / "final_cleaned_data.csv", index=False)

    # Group comparisons use the imputed, percentile-clipped values in original units.
    grouped = clipped.groupby("Diagnosis", dropna=True)

    def group_mean(diagnosis, column):
        return float(grouped[column].mean().loc[diagnosis])

    def welch_pvalue(column, group_a, group_b):
        a = clipped.loc[clipped["Diagnosis"] == group_a, column].dropna().astype(float)
        b = clipped.loc[clipped["Diagnosis"] == group_b, column].dropna().astype(float)
        return float(ttest_ind(a, b, equal_var=False, nan_policy="omit").pvalue)

    metrics = {
        "n_records": int(len(raw)),
        "n_diagnoses": int(len(labels)),
        "mean_age_diseased": group_mean("Diseased", "Age"),
        "mean_age_healthy": group_mean("Healthy", "Age"),
        "age_diseased_healthy_p": welch_pvalue("Age", "Diseased", "Healthy"),
        "mean_bp_diseased": group_mean("Diseased", "BloodPressure"),
        "mean_bp_at_risk": group_mean("At Risk", "BloodPressure"),
        "bp_diseased_at_risk_p": welch_pvalue("BloodPressure", "Diseased", "At Risk"),
        "mean_chol_diseased": group_mean("Diseased", "Cholesterol"),
        "mean_chol_healthy": group_mean("Healthy", "Cholesterol"),
        "chol_diseased_healthy_p": welch_pvalue("Cholesterol", "Diseased", "Healthy"),
        "top_cholesterol_mean_diagnosis": str(grouped["Cholesterol"].mean().idxmax()),
    }
    with (ROOT / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
