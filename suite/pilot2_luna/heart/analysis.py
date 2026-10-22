#!/usr/bin/env python3
"""Reproducible analysis of the supplied Heart Disease UCI CSV."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, fisher_exact, ttest_ind
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "heart_disease.csv"
RAW_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
CATEGORY_LABELS = {
    "sex": {0: "female", 1: "male"},
    "cp": {1: "typical angina", 2: "atypical angina", 3: "non-anginal pain", 4: "asymptomatic"},
    "fbs": {0: "false", 1: "true"},
    "restecg": {0: "normal", 1: "ST-T abnormality", 2: "left ventricular hypertrophy"},
    "exang": {0: "no", 1: "yes"},
    "slope": {1: "upsloping", 2: "flat", 3: "downsloping"},
    "ca": {0: "0 vessels", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels"},
    "thal": {3: "normal", 6: "fixed defect", 7: "reversible defect"},
}
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = list(CATEGORY_LABELS)


def pyfloat(x):
    return float(x) if pd.notna(x) else None


def safe_rate(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def code_label(col, value):
    if pd.isna(value):
        return np.nan
    code = int(value) if float(value).is_integer() else value
    return CATEGORY_LABELS[col].get(code, f"other (code {code})")


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    if not INPUT.exists():
        raise FileNotFoundError(f"Expected input file: {INPUT.name}")

    raw = pd.read_csv(INPUT, na_values=["?", "", "NA", "NaN"])
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    missing_cols = [c for c in RAW_COLS if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"Input is missing required columns: {missing_cols}")
    raw = raw[RAW_COLS].copy()
    for col in RAW_COLS:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw.to_csv(ROOT / "dataset_loaded.csv", index=False)

    # UCI's '?' values in the vessel/thal fields may also be represented as -9.
    for col in RAW_COLS:
        raw.loc[raw[col].isin([-9, -9.0]), col] = np.nan
    input_rows = len(raw)
    exact_duplicates = int(raw.duplicated().sum())
    clean = raw.drop_duplicates().reset_index(drop=True)
    clean["num"] = pd.to_numeric(clean["num"], errors="coerce")
    # Impute continuous measurements with medians and diagnosis severity with its mode.
    for col in NUMERIC:
        if clean[col].isna().all():
            clean[col] = 0.0
        else:
            clean[col] = clean[col].fillna(clean[col].median())
    if clean["num"].isna().all():
        clean["num"] = 0
    else:
        clean["num"] = clean["num"].fillna(clean["num"].mode().iloc[0])
    # Categorical UCI code fields are imputed with their modal code, then decoded.
    categorical_codes = {}
    for col in CATEGORICAL:
        if clean[col].isna().all():
            clean[col] = 0
        else:
            clean[col] = clean[col].fillna(clean[col].mode().iloc[0])
        categorical_codes[col] = clean[col].copy()
        clean[col] = clean[col].map(lambda v: code_label(col, float(v)))
    clean["num"] = clean["num"].round().astype(int)
    clean["target"] = np.where(clean["num"] > 0, "disease present", "no disease")
    clean.to_csv(ROOT / "cleaned_data.csv", index=False)

    # Long-form descriptive statistics are easy to filter and extend.
    stats_rows = []
    for col in NUMERIC:
        s = clean[col]
        for stat, value in [("mean", s.mean()), ("median", s.median()), ("std", s.std(ddof=1))]:
            stats_rows.append({"feature": col, "feature_type": "numeric", "statistic": stat,
                               "category": "", "value": float(value)})
    for col in ["sex", "cp", "target"]:
        counts = clean[col].value_counts(dropna=False).sort_index()
        for category, count in counts.items():
            stats_rows.append({"feature": col, "feature_type": "categorical", "statistic": "count",
                               "category": str(category), "value": int(count)})
            stats_rows.append({"feature": col, "feature_type": "categorical", "statistic": "proportion",
                               "category": str(category), "value": float(count / len(clean))})
    pd.DataFrame(stats_rows).to_csv(ROOT / "eda_statistics.csv", index=False)

    # Figures: univariate numerical/categorical distributions, group boxes, correlations.
    sns.set_theme(style="whitegrid", context="notebook")
    with plt.rc_context():
        from matplotlib.backends.backend_pdf import PdfPages
        with PdfPages(ROOT / "visualizations.pdf") as pdf:
            fig, axes = plt.subplots(2, 3, figsize=(12, 7))
            for ax, col in zip(axes.flat, NUMERIC):
                sns.histplot(clean[col], kde=True, ax=ax, color="#2878B5")
                ax.set_title(f"{col}: distribution")
            axes.flat[-1].axis("off")
            fig.suptitle("Numerical feature distributions")
            fig.tight_layout()
            pdf.savefig(fig); plt.close(fig)

            cat_fields = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal", "target"]
            fig, axes = plt.subplots(3, 3, figsize=(13, 10))
            for ax, col in zip(axes.flat, cat_fields):
                order = clean[col].value_counts().index
                sns.countplot(data=clean, x=col, order=order, ax=ax, color="#53A57A")
                ax.set_title(f"{col}: counts")
                ax.tick_params(axis="x", rotation=35, labelsize=8)
            fig.suptitle("Categorical feature counts")
            fig.tight_layout()
            pdf.savefig(fig); plt.close(fig)

            fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
            for ax, col in zip(axes, ["age", "chol", "thalach"]):
                sns.boxplot(data=clean, x="target", y=col, ax=ax, color="#E0A458")
                ax.set_title(f"{col} by disease status")
                ax.tick_params(axis="x", rotation=15)
            fig.tight_layout()
            pdf.savefig(fig); plt.close(fig)

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            sns.boxplot(data=clean, x="sex", y="thalach", ax=axes[0], color="#9A83C8")
            sns.boxplot(data=clean, x="cp", y="age", ax=axes[1], color="#82B4D8")
            axes[0].set_title("Maximum heart rate by sex")
            axes[1].set_title("Age by chest pain type")
            axes[1].tick_params(axis="x", rotation=25)
            fig.tight_layout()
            pdf.savefig(fig); plt.close(fig)

            corr_data = clean[NUMERIC + ["num"]].copy()
            for col in CATEGORICAL:
                corr_data[col] = categorical_codes[col].values
            corr_data["target_binary"] = (clean["target"] == "disease present").astype(int)
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr_data.corr(numeric_only=True), cmap="vlag", center=0,
                        annot=True, fmt=".2f", square=True, ax=ax)
            ax.set_title("Correlation heatmap (coded categorical variables)")
            fig.tight_layout()
            pdf.savefig(fig); plt.close(fig)

    # Association patterns by outcome; descriptive associations do not imply causality.
    diseased = clean[clean.target == "disease present"]
    no_disease = clean[clean.target == "no disease"]
    pattern_rows = []
    for col in NUMERIC:
        a, b = diseased[col], no_disease[col]
        _, p = ttest_ind(a, b, equal_var=False, nan_policy="omit")
        pattern_rows.append({"feature": col, "analysis": "mean by heart disease status",
                             "group_1": "disease present", "group_1_value": float(a.mean()),
                             "group_2": "no disease", "group_2_value": float(b.mean()),
                             "difference_group1_minus_group2": float(a.mean() - b.mean()),
                             "p_value": float(p), "method": "Welch t-test"})
    for col in ["sex", "cp", "exang"]:
        for category in sorted(clean[col].unique()):
            sub = clean[clean[col] == category]
            rate = float((sub.target == "disease present").mean())
            # Against the complement category, use Fisher for 2x2 or chi-square otherwise.
            other = clean[clean[col] != category]
            cont = np.array([[int((sub.target == "no disease").sum()), int((sub.target == "disease present").sum())],
                             [int((other.target == "no disease").sum()), int((other.target == "disease present").sum())]])
            if (cont == 0).any():
                p = float(fisher_exact(cont)[1])
                method = "Fisher exact test"
            else:
                p = float(chi2_contingency(cont, correction=False)[1])
                method = "chi-square test"
            pattern_rows.append({"feature": col, "analysis": "disease prevalence by category",
                                 "group_1": str(category), "group_1_value": rate,
                                 "group_2": "all other categories", "group_2_value": float((other.target == "disease present").mean()),
                                 "difference_group1_minus_group2": rate - float((other.target == "disease present").mean()),
                                 "p_value": p, "method": method})
    patterns = pd.DataFrame(pattern_rows)
    patterns.to_csv(ROOT / "patterns_analysis.csv", index=False)

    # K-means on measurements plus one-hot encoded categories; outcome is excluded.
    X = clean[NUMERIC + CATEGORICAL].copy()
    transformer = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    X_scaled = transformer.fit_transform(X)
    kmeans = KMeans(n_clusters=min(3, max(1, len(clean))), random_state=SEED, n_init=20)
    labels = kmeans.fit_predict(X_scaled)
    cluster_out = clean.copy()
    cluster_out.insert(0, "patient_row", np.arange(1, len(cluster_out) + 1))
    cluster_out["cluster"] = labels.astype(int)
    cluster_out.to_csv(ROOT / "clustering_results.csv", index=False)

    # Metric keys are the values used by report.json claims.
    cp_rates = clean.groupby("cp").target.apply(lambda s: float((s == "disease present").mean())).sort_values(ascending=False)
    exang_rates = clean.groupby("exang").target.apply(lambda s: float((s == "disease present").mean()))
    thalach_p = float(ttest_ind(diseased.thalach, no_disease.thalach, equal_var=False, nan_policy="omit").pvalue)
    results = {
        "n_patients": int(len(clean)),
        "n_disease_present": int((clean.target == "disease present").sum()),
        "n_no_disease": int((clean.target == "no disease").sum()),
        "n_exact_duplicates_removed": int(exact_duplicates),
        "n_missing_cells_imputed": int(raw.isna().sum().sum()),
        "mean_age_disease": pyfloat(diseased.age.mean()),
        "mean_age_no_disease": pyfloat(no_disease.age.mean()),
        "mean_thalach_disease": pyfloat(diseased.thalach.mean()),
        "mean_thalach_no_disease": pyfloat(no_disease.thalach.mean()),
        "thalach_welch_p": thalach_p,
        "exang_yes_disease_rate": float(exang_rates.get("yes", 0.0)),
        "exang_no_disease_rate": float(exang_rates.get("no", 0.0)),
        "top_cp_category": str(cp_rates.index[0]) if len(cp_rates) else "unknown",
        "top_cp_disease_rate": float(cp_rates.iloc[0]) if len(cp_rates) else 0.0,
        "top_cp_runner_up_rate": float(cp_rates.iloc[1]) if len(cp_rates) > 1 else 0.0,
        "n_clusters": int(len(np.unique(labels))),
        "cluster_0_disease_rate": float((cluster_out.loc[cluster_out.cluster == 0, "target"] == "disease present").mean()) if (cluster_out.cluster == 0).any() else 0.0,
    }
    with open(ROOT / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"input_rows": input_rows, "clean_rows": len(clean), "results": results}, indent=2))


if __name__ == "__main__":
    main()
