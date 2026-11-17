"""Reproducible visual and summary analysis of the UCI credit default workbook."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, ttest_ind


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "default of credit card clients.xls"
TARGET = "default payment next month"
SEED = 0


def main():
    sns.set_theme(style="whitegrid", context="notebook")
    # The first workbook row contains field labels; the second begins the records.
    df = pd.read_excel(INPUT, header=1)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")].copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])

    continuous = [
        "LIMIT_BAL", "AGE",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ]
    coded_categorical = ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

    # Numerical feature histograms.
    fig, axes = plt.subplots(4, 4, figsize=(17, 14))
    for ax, col in zip(axes.flat, continuous):
        sns.histplot(data=df, x=col, bins=35, color="#3978a8", ax=ax)
        ax.set_title(col)
        ax.set_ylabel("Customers")
    for ax in axes.flat[len(continuous):]:
        ax.remove()
    fig.suptitle("Numerical feature distributions", fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(ROOT / "numerical_histograms.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # The coded fields represent categories or ordered repayment-status values.
    cat_cols = coded_categorical + [TARGET]
    fig, axes = plt.subplots(5, 2, figsize=(14, 19))
    for ax, col in zip(axes.flat, cat_cols):
        counts = df[col].value_counts().sort_index()
        sns.barplot(x=counts.index.astype(str), y=counts.values, color="#56a58b", ax=ax)
        ax.set_title("Default next month" if col == TARGET else col)
        ax.set_xlabel("Default (0 = no, 1 = yes)" if col == TARGET else "Category code")
        ax.set_ylabel("Customers")
        ax.tick_params(axis="x", rotation=0)
    fig.suptitle("Categorical and repayment-status counts", fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(ROOT / "categorical_bar_plots.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Deterministic sample and small vertical jitter make the binary outcome legible.
    scatter_features = ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"]
    sample = df.sample(n=min(5000, len(df)), random_state=SEED).copy()
    rng = np.random.default_rng(SEED)
    y_jitter = sample[TARGET].to_numpy(dtype=float) + rng.uniform(-0.045, 0.045, len(sample))
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, col in zip(axes.flat, scatter_features):
        ax.scatter(sample[col], y_jitter, s=13, alpha=0.25, color="#8a4f9e", linewidths=0)
        ax.set_title(f"{col} by next-month default status")
        ax.set_xlabel(col)
        ax.set_ylabel("Default status (jittered)")
        ax.set_yticks([0, 1], labels=["No default", "Default"])
    fig.suptitle("Numerical features and default status (deterministic sample)", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(ROOT / "scatter_plots.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Correlation map uses numeric fields but omits the arbitrary row identifier.
    corr = df.drop(columns=["ID"], errors="ignore").corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(corr, cmap="vlag", center=0, square=True, linewidths=0.25,
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Feature correlation heatmap (ID excluded)", pad=14)
    fig.tight_layout()
    fig.savefig(ROOT / "correlation_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    defaulted = df.loc[df[TARGET] == 1]
    nondefaulted = df.loc[df[TARGET] == 0]
    positive_pay0 = df["PAY_0"] > 0
    default_rate_positive = float(df.loc[positive_pay0, TARGET].mean())
    default_rate_nonpositive = float(df.loc[~positive_pay0, TARGET].mean())
    pay0_table = pd.crosstab(positive_pay0, df[TARGET]).reindex(index=[False, True], columns=[0, 1], fill_value=0)
    pay0_chi2_p = float(chi2_contingency(pay0_table, correction=False)[1])

    limit_ttest_p = float(ttest_ind(defaulted["LIMIT_BAL"], nondefaulted["LIMIT_BAL"], equal_var=False).pvalue)
    payamt_ttest_p = float(ttest_ind(defaulted["PAY_AMT1"], nondefaulted["PAY_AMT1"], equal_var=False).pvalue)

    education_names = {
        0: "Unknown code 0", 1: "Graduate school", 2: "University", 3: "High school",
        4: "Other", 5: "Unknown code 5", 6: "Unknown code 6",
    }
    education_rates = df.groupby("EDUCATION", observed=True)[TARGET].agg(["mean", "size"])
    # Retain observed categories only; stable sorting resolves exact ties by code.
    top_education_code = int(education_rates.sort_values(["mean"], ascending=False, kind="mergesort").index[0])

    results = {
        "n_customers": int(len(df)),
        "default_count": int((df[TARGET] == 1).sum()),
        "overall_default_rate": float(df[TARGET].mean()),
        "mean_limit_default": float(defaulted["LIMIT_BAL"].mean()),
        "mean_limit_nondefault": float(nondefaulted["LIMIT_BAL"].mean()),
        "limit_welch_p": limit_ttest_p,
        "mean_pay_amt1_default": float(defaulted["PAY_AMT1"].mean()),
        "mean_pay_amt1_nondefault": float(nondefaulted["PAY_AMT1"].mean()),
        "pay_amt1_welch_p": payamt_ttest_p,
        "default_rate_pay0_positive": default_rate_positive,
        "default_rate_pay0_nonpositive": default_rate_nonpositive,
        "pay0_default_chi2_p": pay0_chi2_p,
        "top_education_label": str(education_names.get(top_education_code, f"Education code {top_education_code}")),
        "top_education_default_rate": float(education_rates.loc[top_education_code, "mean"]),
    }
    with (ROOT / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
