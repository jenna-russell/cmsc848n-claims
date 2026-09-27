#!/usr/bin/env python3
"""Reproducible cleaning, summary analysis, and figures for Palmer penguins."""

from pathlib import Path
import json
import random
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns


SEED = 0
random.seed(SEED)
np.random.seed(SEED)
sns.set_theme(style="whitegrid", context="notebook")
ROOT = Path(__file__).resolve().parent

NUMERIC = [
    "Culmen Length (mm)", "Culmen Depth (mm)", "Flipper Length (mm)",
    "Body Mass (g)", "Delta 15 N (o/oo)", "Delta 13 C (o/oo)",
]
CATEGORICAL = ["Species", "Region", "Island", "Stage", "Clutch Completion", "Sex"]
ENCODE = ["Species", "Region", "Island", "Stage", "Clutch Completion", "Sex"]


def clean_data():
    # Read both provided inputs. The compact file contains repeated records for
    # penguins already represented in the richer LTER table; use it to confirm
    # the expected core schema, while retaining one comprehensive row per bird.
    lter = pd.read_csv(ROOT / "penguins_lter.csv")
    compact = pd.read_csv(ROOT / "penguins_size.csv")
    expected = {"species", "island", "culmen_length_mm", "culmen_depth_mm",
                "flipper_length_mm", "body_mass_g", "sex"}
    if not expected.issubset(set(compact.columns.str.lower())):
        raise ValueError("penguins_size.csv is missing expected core fields")

    df = lter.drop_duplicates().copy()
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median = df[col].median()
        df[col] = df[col].fillna(0.0 if pd.isna(median) else float(median))
    for col in df.select_dtypes(include=["object", "string"]).columns:
        values = df[col].astype("string").str.strip()
        values = values.replace({"": pd.NA, ".": pd.NA, "NA": pd.NA, "N/A": pd.NA})
        df[col] = values
        if df[col].isna().any():
            mode = df[col].mode(dropna=True)
            fill = str(mode.iloc[0]) if len(mode) else "Unknown"
            df[col] = df[col].fillna(fill)
    df = df.drop_duplicates().reset_index(drop=True)

    # One-hot encodings support downstream models while preserving labels.
    encoded = pd.get_dummies(df[ENCODE], prefix=ENCODE, dtype=int)
    df = pd.concat([df, encoded], axis=1)
    return df


def summary_table(df):
    rows = []
    for col in NUMERIC:
        series = pd.to_numeric(df[col], errors="coerce")
        for statistic, value in (("mean", series.mean()), ("median", series.median()),
                                 ("std", series.std(ddof=1))):
            rows.append({"section": "numeric", "variable": col, "statistic": statistic,
                         "category": "", "value": float(value)})
    for col in CATEGORICAL:
        counts = df[col].value_counts(dropna=False)
        for category, count in counts.items():
            rows.append({"section": "categorical", "variable": col, "statistic": "count",
                         "category": str(category), "value": int(count)})
            rows.append({"section": "categorical", "variable": col, "statistic": "proportion",
                         "category": str(category), "value": float(count / len(df))})
    return pd.DataFrame(rows)


def welch(a, b):
    return float(stats.ttest_ind(a, b, equal_var=False, nan_policy="omit").pvalue)


def run_analysis():
    df = clean_data()
    df.to_csv(ROOT / "cleaned_data.csv", index=False)
    summary_table(df).to_csv(ROOT / "eda_results.csv", index=False)

    # Focused, data-derived quantities used in the report.
    species_counts = df["Species"].value_counts()
    gentoo = df.loc[df["Species"].str.startswith("Gentoo"), "Body Mass (g)"]
    adelie_mass = df.loc[df["Species"].str.startswith("Adelie"), "Body Mass (g)"]
    gentoo_flipper = df.loc[df["Species"].str.startswith("Gentoo"), "Flipper Length (mm)"]
    adelie_flipper = df.loc[df["Species"].str.startswith("Adelie"), "Flipper Length (mm)"]
    chinstrap_bill = df.loc[df["Species"].str.startswith("Chinstrap"), "Culmen Length (mm)"]
    adelie_bill = df.loc[df["Species"].str.startswith("Adelie"), "Culmen Length (mm)"]
    corr = stats.linregress(df["Culmen Length (mm)"], df["Flipper Length (mm)"])
    result = {
        "n_penguins": int(len(df)),
        "n_species": int(df["Species"].nunique()),
        "top_species": str(species_counts.index[0]),
        "top_species_count": int(species_counts.iloc[0]),
        "mean_body_mass_g_gentoo": float(gentoo.mean()),
        "mean_body_mass_g_adelie": float(adelie_mass.mean()),
        "body_mass_g_gentoo_adelie_p": welch(gentoo, adelie_mass),
        "mean_flipper_mm_gentoo": float(gentoo_flipper.mean()),
        "mean_flipper_mm_adelie": float(adelie_flipper.mean()),
        "flipper_mm_gentoo_adelie_p": welch(gentoo_flipper, adelie_flipper),
        "mean_bill_mm_chinstrap": float(chinstrap_bill.mean()),
        "mean_bill_mm_adelie": float(adelie_bill.mean()),
        "bill_mm_chinstrap_adelie_p": welch(chinstrap_bill, adelie_bill),
        "bill_flipper_pearson_r": float(corr.rvalue),
        "bill_flipper_slope": float(corr.slope),
        "bill_flipper_p": float(corr.pvalue),
    }
    (ROOT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    make_figures(df)


def make_figures(df):
    pdf_path = ROOT / "visualizations.pdf"
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(pdf_path) as pdf:
        # Numerical distributions.
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        for ax, col in zip(axes.flat, NUMERIC):
            sns.histplot(data=df, x=col, kde=True, ax=ax, color="#2878B5")
            ax.set_title(col)
        fig.suptitle("Distributions of numerical penguin measurements", y=1.02)
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Category compositions.
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for ax, col in zip(axes.flat, CATEGORICAL):
            order = df[col].value_counts().index
            sns.countplot(data=df, x=col, order=order, ax=ax, color="#59A14F")
            ax.set_title(col); ax.tick_params(axis="x", rotation=35)
        fig.suptitle("Penguin category counts", y=1.02)
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Measurement differences by species and island.
        fig, axes = plt.subplots(3, 2, figsize=(14, 14))
        for ax, col in zip(axes.flat, NUMERIC):
            sns.boxplot(data=df, x="Species", y=col, ax=ax, color="#F28E2B")
            ax.set_title(f"{col} by species"); ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        fig, axes = plt.subplots(3, 2, figsize=(13, 14))
        for ax, col in zip(axes.flat, NUMERIC):
            sns.boxplot(data=df, x="Island", y=col, ax=ax, color="#76B7B2")
            ax.set_title(f"{col} by island")
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # All pairwise relationships among the four core body measurements.
        body = NUMERIC[:4]
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        pairs = [(body[i], body[j]) for i in range(len(body)) for j in range(i + 1, len(body))]
        palette = dict(zip(df["Species"].unique(), sns.color_palette("colorblind", df["Species"].nunique())))
        for ax, (x, y) in zip(axes.flat, pairs):
            sns.scatterplot(data=df, x=x, y=y, hue="Species", palette=palette,
                            alpha=0.75, s=35, ax=ax, legend=False)
            sns.regplot(data=df, x=x, y=y, scatter=False, color="black", ax=ax,
                        line_kws={"linewidth": 1.5})
            ax.set_title(f"{x} vs {y}")
        fig.suptitle("Relationships among body measurements with linear fits", y=1.02)
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

    # Dedicated requested correlation plot.
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(data=df, x="Culmen Length (mm)", y="Flipper Length (mm)",
                    hue="Species", alpha=0.8, s=55, ax=ax)
    sns.regplot(data=df, x="Culmen Length (mm)", y="Flipper Length (mm)",
                scatter=False, color="black", ax=ax,
                line_kws={"label": "Linear regression", "linewidth": 2})
    ax.set_title("Bill length and flipper length")
    ax.legend(title="Species", loc="best")
    fig.tight_layout()
    fig.savefig(ROOT / "correlation_analysis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        run_analysis()
