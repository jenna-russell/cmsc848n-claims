"""Reproducible analysis of the UCI Heart Disease Cleveland subset."""
from pathlib import Path
import json
import os
import warnings

import numpy as np
import pandas as pd
os.environ.setdefault("MPLCONFIGDIR", "/tmp/heart_disease_mplconfig")
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "heart+disease" / "processed.cleveland.data"
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal", "target"]
CP_LABELS = {1: "typical_angina", 2: "atypical_angina", 3: "non_anginal_pain", 4: "asymptomatic"}


def main():
    np.random.seed(0)
    warnings.filterwarnings("ignore", category=FutureWarning)
    # The processed Cleveland subset has the 14 commonly analyzed attributes.
    raw = pd.read_csv(INPUT, header=None, names=COLS, na_values=["?", "", "NA"])
    raw.to_csv(ROOT / "dataset_loaded.csv", index=False)
    raw.to_csv(ROOT / "heart_disease.csv", index=False)

    data = pd.read_csv(ROOT / "heart_disease.csv", na_values=["?", "", "NA"])
    data = data.drop_duplicates().reset_index(drop=True)
    data[COLS] = data[COLS].apply(pd.to_numeric, errors="coerce")
    # Treat encoded category columns as categories and fill missing entries with their mode.
    data["target"] = (data["num"] > 0).astype(int)
    for col in CATEGORICAL:
        source = "num" if col == "target" else col
        if col == "target":
            continue
        mode = data[col].mode(dropna=True)
        data[col] = data[col].fillna(mode.iloc[0] if not mode.empty else 0)
    for col in NUMERIC:
        data[col] = data[col].fillna(data[col].median())
    # Preserve the original ordinal diagnosis as a documented numeric source field;
    # target is the binary presence/absence variable used in analysis.
    data.to_csv(ROOT / "cleaned_data.csv", index=False)

    eda_rows = []
    for col in NUMERIC:
        for stat_name, value in [("mean", data[col].mean()), ("median", data[col].median()),
                                 ("std", data[col].std())]:
            eda_rows.append({"feature": col, "statistic": stat_name, "category": "", "value": float(value)})
    for col in CATEGORICAL:
        counts = data[col].value_counts(dropna=False).sort_index()
        for category, count in counts.items():
            label = CP_LABELS.get(int(category), str(int(category))) if col == "cp" else str(int(category))
            eda_rows.append({"feature": col, "statistic": "count", "category": label, "value": int(count)})
            eda_rows.append({"feature": col, "statistic": "share", "category": label,
                             "value": float(count / len(data))})
    pd.DataFrame(eda_rows).to_csv(ROOT / "eda_statistics.csv", index=False)

    # Derived comparison values and tests used by both the patterns table and report.
    disease = data["target"] == 1
    no_disease = ~disease
    mean_age_yes, mean_age_no = float(data.loc[disease, "age"].mean()), float(data.loc[no_disease, "age"].mean())
    mean_hr_yes, mean_hr_no = float(data.loc[disease, "thalach"].mean()), float(data.loc[no_disease, "thalach"].mean())
    exang_yes = float(data.loc[disease, "exang"].mean())
    exang_no = float(data.loc[no_disease, "exang"].mean())
    age_p = float(stats.ttest_ind(data.loc[disease, "age"], data.loc[no_disease, "age"], equal_var=False).pvalue)
    hr_p = float(stats.ttest_ind(data.loc[disease, "thalach"], data.loc[no_disease, "thalach"], equal_var=False).pvalue)
    exang_table = pd.crosstab(data["target"], data["exang"]).reindex(index=[0, 1], columns=[0.0, 1.0], fill_value=0)
    exang_p = float(stats.chi2_contingency(exang_table, correction=False).pvalue)
    corr = float(data["age"].corr(data["target"]))

    pattern_rows = [
        {"feature": "age", "comparison": "mean_age_target1_minus_target0", "group_0": mean_age_no,
         "group_1": mean_age_yes, "difference": mean_age_yes - mean_age_no, "test": "Welch t-test", "p_value": age_p},
        {"feature": "thalach", "comparison": "mean_thalach_target1_minus_target0", "group_0": mean_hr_no,
         "group_1": mean_hr_yes, "difference": mean_hr_yes - mean_hr_no, "test": "Welch t-test", "p_value": hr_p},
        {"feature": "exang", "comparison": "prevalence_target1_minus_target0", "group_0": exang_no,
         "group_1": exang_yes, "difference": exang_yes - exang_no, "test": "Pearson chi-square", "p_value": exang_p},
        {"feature": "age", "comparison": "Pearson correlation with binary target", "group_0": np.nan,
         "group_1": np.nan, "difference": corr, "test": "Pearson correlation", "p_value": np.nan},
    ]
    pd.DataFrame(pattern_rows).to_csv(ROOT / "patterns_analysis.csv", index=False)

    sns.set_theme(style="whitegrid")
    with PdfPages(ROOT / "visualizations.pdf") as pdf:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
        for ax, col in zip(axes.flat, NUMERIC):
            sns.histplot(data=data, x=col, kde=True, ax=ax, color="#2878B5")
            ax.set_title(f"{col} distribution")
        axes.flat[-1].axis("off")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, axes = plt.subplots(3, 3, figsize=(12, 9))
        for ax, col in zip(axes.flat, CATEGORICAL):
            order = sorted(data[col].unique())
            sns.countplot(data=data, x=col, order=order, ax=ax, color="#55A868")
            ax.set_title(f"{col} counts")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        sns.boxplot(data=data, x="sex", y="age", ax=axes[0], color="#CCB974")
        axes[0].set_title("Age by sex (0=female, 1=male)")
        sns.boxplot(data=data, x="cp", y="thalach", ax=axes[1], color="#64B5CD")
        axes[1].set_title("Maximum heart rate by chest pain type")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 9))
        sns.heatmap(data.corr(numeric_only=True), cmap="vlag", center=0, annot=True, fmt=".2f", ax=ax)
        ax.set_title("Feature correlation heatmap")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # Cluster on standardized patient measurements, excluding both diagnosis fields.
    cluster_features = [c for c in COLS if c not in ("num",)]
    X = StandardScaler().fit_transform(data[cluster_features])
    labels = KMeans(n_clusters=3, random_state=0, n_init=10).fit_predict(X)
    clustered = data.copy()
    clustered.insert(0, "patient_id", np.arange(1, len(data) + 1))
    clustered["cluster"] = labels.astype(int)
    clustered.to_csv(ROOT / "clustering_results.csv", index=False)

    cp_counts = data["cp"].value_counts().sort_index()
    top_cp = int(cp_counts.idxmax())
    results = {
        "n_patients": int(len(data)),
        "age_mean": float(data["age"].mean()), "chol_mean": float(data["chol"].mean()),
        "thalach_mean": float(data["thalach"].mean()),
        "mean_age_disease": mean_age_yes, "mean_age_no_disease": mean_age_no,
        "mean_thalach_disease": mean_hr_yes, "mean_thalach_no_disease": mean_hr_no,
        "exang_rate_disease": exang_yes, "exang_rate_no_disease": exang_no,
        "age_welch_p": age_p, "thalach_welch_p": hr_p, "exang_chi2_p": exang_p,
        "age_target_corr": corr,
        "top_cp_type": CP_LABELS[top_cp],
        "top_cp_count": int(cp_counts.loc[top_cp]),
        "cp_1_count": int(cp_counts.get(1, 0)), "cp_2_count": int(cp_counts.get(2, 0)),
        "cp_3_count": int(cp_counts.get(3, 0)), "cp_4_count": int(cp_counts.get(4, 0)),
        "n_clusters": int(len(np.unique(labels))),
    }
    with open(ROOT / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
