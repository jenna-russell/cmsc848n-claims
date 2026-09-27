#!/usr/bin/env python3
"""Reproducible analysis of the UCI Adult income data (offline)."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             RocCurveDisplay)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
from scipy.stats import chi2_contingency

SEED = 0
HERE = Path(__file__).resolve().parent
COLS = ["age", "workclass", "fnlwgt", "education", "education_num",
        "marital_status", "occupation", "relationship", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week", "native_country",
        "income"]
NUMERIC = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = [c for c in COLS if c not in NUMERIC + ["income"]]


def read_adult(path: Path, split: str) -> pd.DataFrame:
    frame = pd.read_csv(path, header=None, names=COLS, comment="|", skipinitialspace=True,
                        na_values=["?"], skip_blank_lines=True)
    for col in CATEGORICAL + ["income"]:
        frame[col] = frame[col].astype("string").str.strip()
    for col in NUMERIC:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["income"] = frame["income"].str.rstrip(".")
    frame["income"] = frame["income"].map({"<=50K": 0, ">50K": 1})
    frame["source_split"] = split
    return frame


def normalize_and_clean(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    # Reject unusable/invalid outcomes and physically impossible negative measures.
    data = data.loc[data.income.notna()].copy()
    for col in ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]:
        data.loc[data[col] < 0, col] = np.nan
    data.loc[(data.age < 17) | (data.age > 100), "age"] = np.nan
    # Deterministic, training-set-only imputation; retain readable categorical values.
    train = data[data.source_split == "train"]
    for col in NUMERIC:
        fallback = train[col].median()
        if pd.isna(fallback):
            fallback = data[col].median()
        data[col] = data[col].fillna(fallback)
    for col in CATEGORICAL:
        modes = train[col].mode(dropna=True)
        fallback = modes.iloc[0] if len(modes) else "Unknown"
        data[col] = data[col].fillna(fallback).astype(str)
    data["income"] = data["income"].astype(int)
    data["source_split"] = data["source_split"].astype(str)
    data.insert(0, "record_id", np.arange(len(data), dtype=int))
    return data


def pct_table(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    return frame.groupby(key, observed=True)["income"].agg(["mean", "count"]).sort_values("mean", ascending=False)


def pvalue_for_binary_group(frame: pd.DataFrame, group_col: str, a: str, b: str) -> float:
    sub = frame[frame[group_col].isin([a, b])]
    tab = pd.crosstab(sub[group_col], sub.income).reindex(index=[a, b], columns=[0, 1], fill_value=0)
    return float(chi2_contingency(tab, correction=False)[1])


def format_pvalue(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3g}"


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    train_raw = read_adult(HERE / "adult.data", "train")
    test_raw = read_adult(HERE / "adult.test", "test")
    cleaned = normalize_and_clean(pd.concat([train_raw, test_raw], ignore_index=True))
    cleaned.to_csv(HERE / "cleaned_data.csv", index=False)

    train = cleaned[cleaned.source_split == "train"].copy()
    test = cleaned[cleaned.source_split == "test"].copy()
    X_train, y_train = train[NUMERIC + CATEGORICAL], train.income
    X_test, y_test = test[NUMERIC + CATEGORICAL], test.income
    prep = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUMERIC),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    model = Pipeline([("preprocess", prep),
                      ("classifier", LogisticRegression(max_iter=1000, solver="liblinear", random_state=SEED))])
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }
    predictions_frame = test[["record_id", "source_split", "income"]].rename(columns={"income": "actual_income_over_50k"}).copy()
    predictions_frame["predicted_income_over_50k"] = predictions.astype(int)
    predictions_frame["probability_over_50k"] = probabilities
    for key, value in metrics.items():
        predictions_frame[f"test_{key}"] = value
    predictions_frame.to_csv(HERE / "model_predictions.csv", index=False)
    joblib.dump(model, HERE / "model_checkpoint.pkl")

    # K-means uses scaled numeric values and one-hot categorical values; target excluded.
    cluster_prep = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    matrix = cluster_prep.fit_transform(cleaned[NUMERIC + CATEGORICAL])
    kmeans = KMeans(n_clusters=4, random_state=SEED, n_init=10)
    labels = kmeans.fit_predict(matrix)
    assignments = cleaned[["record_id", "source_split", "income"]].copy()
    assignments["cluster"] = labels.astype(int)
    assignments.to_csv(HERE / "cluster_assignments.csv", index=False)
    profile_rows = []
    for cluster in range(4):
        group = cleaned.loc[labels == cluster]
        row = {"cluster": int(cluster), "n_records": int(len(group)),
               "income_over_50k_share": float(group.income.mean()),
               "mean_age": float(group.age.mean()),
               "mean_hours_per_week": float(group.hours_per_week.mean()),
               "mean_education_num": float(group.education_num.mean())}
        for col in ["sex", "marital_status", "education", "occupation", "relationship"]:
            row[f"modal_{col}"] = str(group[col].mode().iloc[0])
        profile_rows.append(row)
    profiles = pd.DataFrame(profile_rows)
    profiles.to_csv(HERE / "clustering_results.csv", index=False)

    # Data-derived values referenced by report.json claims.
    overall_rate = float(cleaned.income.mean())
    sex_rates = cleaned.groupby("sex").income.mean()
    marital_rates = cleaned.groupby("marital_status").income.mean()
    college_set = {"Bachelors", "Masters", "Doctorate", "Prof-school"}
    college_rate = float(cleaned.loc[cleaned.education.isin(college_set), "income"].mean())
    noncollege_rate = float(cleaned.loc[~cleaned.education.isin(college_set), "income"].mean())
    adult = cleaned[cleaned.age >= 30]
    under30 = cleaned[cleaned.age < 30]
    age30_rate, under30_rate = float(adult.income.mean()), float(under30.income.mean())
    p_sex = pvalue_for_binary_group(cleaned, "sex", "Male", "Female")
    p_edu = float(chi2_contingency(pd.crosstab(cleaned.education.isin(college_set), cleaned.income), correction=False)[1])
    p_marital = float(chi2_contingency(pd.crosstab(cleaned.marital_status == "Married-civ-spouse", cleaned.income), correction=False)[1])
    top_education = str(pct_table(cleaned, "education").index[0])
    top_education_rate = float(pct_table(cleaned, "education").iloc[0]["mean"])
    results = {
        "n_records": int(len(cleaned)), "n_train": int(len(train)), "n_test": int(len(test)),
        "n_missing_raw": int(pd.concat([train_raw, test_raw], ignore_index=True).isna().sum().sum()),
        "income_over_50k_share": overall_rate,
        "male_income_over_50k_share": float(sex_rates.get("Male", np.nan)),
        "female_income_over_50k_share": float(sex_rates.get("Female", np.nan)),
        "college_income_over_50k_share": college_rate,
        "noncollege_income_over_50k_share": noncollege_rate,
        "age_30_plus_income_over_50k_share": age30_rate,
        "under_30_income_over_50k_share": under30_rate,
        "married_civ_spouse_income_over_50k_share": float(marital_rates.get("Married-civ-spouse", np.nan)),
        "never_married_income_over_50k_share": float(marital_rates.get("Never-married", np.nan)),
        "male_female_chi2_p": p_sex, "college_noncollege_chi2_p": p_edu,
        "married_other_chi2_p": p_marital,
        "significance_alpha": 0.05,
        "top_education": top_education, "top_education_income_share": top_education_rate,
        "n_clusters": int(profiles.shape[0]),
        "highest_cluster_income_share": float(profiles.income_over_50k_share.max()),
        "lowest_cluster_income_share": float(profiles.income_over_50k_share.min()),
        **metrics,
    }
    with (HERE / "results.json").open("w") as f:
        json.dump(results, f, indent=2, allow_nan=False)

    # Figures used by the PDF and the report claims.
    income_by_education = pct_table(cleaned, "education").sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(income_by_education.index, income_by_education["mean"], color="#3973ac")
    ax.set(xlabel="Share with income > $50K", title="Income > $50K by education")
    ax.set_xlim(0, max(.1, float(income_by_education["mean"].max()) * 1.12))
    fig.tight_layout(); fig.savefig(HERE / "income_by_education.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    Conf = confusion_matrix(y_test, predictions, labels=[0, 1])
    im = ax.imshow(Conf, cmap="Blues")
    ax.set_xticks([0, 1], ["<=50K", ">50K"]); ax.set_yticks([0, 1], ["<=50K", ">50K"])
    ax.set(xlabel="Predicted", ylabel="Actual", title="Held-out confusion matrix")
    for (i, j), v in np.ndenumerate(Conf): ax.text(j, i, str(int(v)), ha="center", va="center")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(HERE / "confusion_matrix.png", dpi=150); plt.close(fig)

    cluster_plot = profiles.sort_values("cluster")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(cluster_plot.cluster.astype(str), cluster_plot.income_over_50k_share, color="#4b9b72")
    ax.set(xlabel="K-means cluster", ylabel="Share with income > $50K", title="Income share by cluster")
    fig.tight_layout(); fig.savefig(HERE / "cluster_income_share.png", dpi=150); plt.close(fig)

    with PdfPages(HERE / "analysis_report.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(8.27, 11.69)); ax.axis("off")
        body = (
            "UCI Adult Income: predictive modeling and clustering\n\n"
            f"The analysis includes {len(cleaned):,} usable records: {len(train):,} training records from adult.data and {len(test):,} held-out records from adult.test. The target is income above $50,000. The observed positive-class share is {overall_rate:.1%}.\n\n"
            "Data preparation\n"
            "The files were read with the UCI 15-column schema; the test-file comment and trailing label periods were handled. Question-mark values and invalid numeric entries were treated as missing. Rows without a recognized income label were excluded. Negative values for nonnegative fields and ages outside 17–100 were treated as anomalous. Numeric gaps were median-imputed from training rows, categorical gaps were filled with training modes, and the cleaned CSV retains readable categories and a binary target.\n\n"
            "Model\n"
            "A logistic regression pipeline one-hot encodes categorical features and median-imputes and standardizes numeric features. It was fit on adult.data and evaluated on adult.test. Thresholded predictions use 0.5. The saved checkpoint includes preprocessing and classifier.\n\n"
            f"Held-out accuracy: {metrics['accuracy']:.3f}; precision: {metrics['precision']:.3f}; recall: {metrics['recall']:.3f}; F1: {metrics['f1_score']:.3f}; ROC-AUC: {metrics['roc_auc']:.3f}.\n\n"
            "Clustering\n"
            "Four-cluster K-means was fit to standardized numeric and one-hot categorical predictors, excluding income. The clustering CSV summarizes each cluster's size, income share, numeric averages, and modal categorical profile; cluster_assignments.csv contains row-level memberships. Cluster labels are descriptive and do not imply causal groups.\n\n"
            "Group patterns\n"
            f"The income-over-$50K share was {sex_rates.get('Male', np.nan):.1%} among men and {sex_rates.get('Female', np.nan):.1%} among women. It was {college_rate:.1%} for people with a bachelor’s, master’s, doctoral, or professional degree, compared with {noncollege_rate:.1%} for other education groups. The share was {age30_rate:.1%} among adults age 30 or older and {under30_rate:.1%} among those younger than 30. Chi-square association p-values were {format_pvalue(p_sex)} for sex, {format_pvalue(p_edu)} for college-level education, and {format_pvalue(p_marital)} for married-couple status. These unadjusted associations are descriptive and do not establish causation."
        )
        ax.text(.07, .95, body, va="top", ha="left", fontsize=10, wrap=True, linespacing=1.35)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        for image_path, title in [("income_by_education.png", "Exploratory analysis: education"),
                                  ("confusion_matrix.png", "Held-out classification results"),
                                  ("cluster_income_share.png", "K-means cluster profiles")]:
            fig, axes = plt.subplots(figsize=(8.27, 11.69)); axes.axis("off")
            axes.set_title(title, fontsize=16, pad=20)
            axes.imshow(plt.imread(HERE / image_path));
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
