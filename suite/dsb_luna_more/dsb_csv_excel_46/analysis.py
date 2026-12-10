"""Train and compare Gaussian and Multinomial Naive Bayes on data.csv."""

import json
import os
import random
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneOut
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler


SEED = 0
random.seed(SEED)
np.random.seed(SEED)


def clean_data(path):
    raw = pd.read_csv(path)
    if raw.shape[1] < 2:
        raise ValueError("data.csv must have at least one feature and one target column")

    # The provided dataset places the outcome in its last column. Coerce all
    # fields to numeric, remove exact duplicate rows, and exclude unknown labels.
    df = raw.copy().drop_duplicates()
    target = df.columns[-1]
    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.loc[df[target].notna()].reset_index(drop=True)
    if df.empty:
        raise ValueError("No rows with a usable target remain after cleaning")
    y = df[target].astype(int)
    if y.nunique() < 2:
        raise ValueError("At least two target classes are required for model comparison")
    X = df.drop(columns=[target]).replace([np.inf, -np.inf], np.nan)
    # Fold-local median imputation and min-max scaling keep preprocessing from
    # seeing the held-out row and make all inputs valid for MultinomialNB.
    return X, y, target, len(raw), len(df)


def make_model(name):
    estimator = GaussianNB() if name == "GaussianNB" else MultinomialNB()
    return make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler(), estimator)


def evaluate_cv(X, y, name):
    predictions = np.empty(len(y), dtype=y.dtype)
    cv = LeaveOneOut()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for train_idx, test_idx in cv.split(X, y):
            model = make_model(name)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            predictions[test_idx] = model.predict(X.iloc[test_idx])

    labels = sorted(y.unique().tolist())
    matrix = confusion_matrix(y, predictions, labels=labels)
    tn, fp, fn, tp = (int(v) for v in matrix.ravel()) if len(labels) == 2 else (0, 0, 0, 0)
    metrics = {
        "model": name,
        "evaluation_method": "Leave-one-out cross-validation",
        "n_samples": int(len(y)),
        "n_classes": int(len(labels)),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, pos_label=labels[-1], zero_division=0)),
        "recall": float(recall_score(y, predictions, pos_label=labels[-1], zero_division=0)),
        "f1": float(f1_score(y, predictions, pos_label=labels[-1], zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "positive_label": str(labels[-1]),
        "seed": SEED,
    }
    # Also fit a final model on all cleaned records for reproducible training.
    final_model = make_model(name)
    final_model.fit(X, y)
    return metrics, predictions, final_model


def save_metrics(metrics, filename):
    pd.DataFrame([metrics]).to_csv(filename, index=False)


def main():
    X, y, target, raw_n, clean_n = clean_data("data.csv")
    g_metrics, g_pred, g_model = evaluate_cv(X, y, "GaussianNB")
    m_metrics, m_pred, m_model = evaluate_cv(X, y, "MultinomialNB")
    save_metrics(g_metrics, "gaussian_model_accuracy.csv")
    save_metrics(m_metrics, "multinomial_model_accuracy.csv")

    metric_names = ["accuracy", "precision", "recall", "f1", "balanced_accuracy"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "Balanced accuracy"]
    x = np.arange(len(metric_names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars_g = ax.bar(x - width / 2, [g_metrics[k] for k in metric_names], width,
                    label="Gaussian Naive Bayes", color="#3B82F6")
    bars_m = ax.bar(x + width / 2, [m_metrics[k] for k in metric_names], width,
                    label="Multinomial Naive Bayes", color="#F59E0B")
    ax.set_title("Naive Bayes model comparison (leave-one-out CV)", pad=14)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    for bars in (bars_g, bars_m):
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    fig.text(0.01, 0.01, f"n={len(y)}; positive class={g_metrics['positive_label']}; "
             f"confusion counts are available in the CSV files.", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    results = {
        "n_rows_raw": int(raw_n),
        "n_rows_clean": int(clean_n),
        "n_features": int(X.shape[1]),
        "n_positive": int((y == y.max()).sum()),
        "n_negative": int((y != y.max()).sum()),
        "target_column": str(target),
        "gaussian_accuracy": float(g_metrics["accuracy"]),
        "multinomial_accuracy": float(m_metrics["accuracy"]),
        "gaussian_precision": float(g_metrics["precision"]),
        "multinomial_precision": float(m_metrics["precision"]),
        "gaussian_recall": float(g_metrics["recall"]),
        "multinomial_recall": float(m_metrics["recall"]),
        "gaussian_f1": float(g_metrics["f1"]),
        "multinomial_f1": float(m_metrics["f1"]),
        "gaussian_balanced_accuracy": float(g_metrics["balanced_accuracy"]),
        "multinomial_balanced_accuracy": float(m_metrics["balanced_accuracy"]),
        "gaussian_true_positives": int(g_metrics["tp"]),
        "multinomial_true_positives": int(m_metrics["tp"]),
        "gaussian_false_negatives": int(g_metrics["fn"]),
        "multinomial_false_negatives": int(m_metrics["fn"]),
    }
    # Compare observed target rates across the binary economic indicators.
    outcome = y.astype(float)
    condition_rates = {
        "M2 growth >10%": float(outcome[X.iloc[:, 1] == 1].mean()),
        "M2 growth <=10%": float(outcome[X.iloc[:, 1] == 0].mean()),
        "Land supply growth >10%": float(outcome[X.iloc[:, 2] == 1].mean()),
        "Land supply growth <=10%": float(outcome[X.iloc[:, 2] == 0].mean()),
        "Population net inflow": float(outcome[X.iloc[:, 3] == 1].mean()),
        "No population net inflow": float(outcome[X.iloc[:, 3] == 0].mean()),
    }
    results.update({
        "n_condition_states": int(len(condition_rates)),
        "m2_high_price_rise_rate": float(outcome[X.iloc[:, 1] == 1].mean()),
        "m2_low_price_rise_rate": float(outcome[X.iloc[:, 1] == 0].mean()),
        "land_high_price_rise_rate": float(outcome[X.iloc[:, 2] == 1].mean()),
        "land_low_price_rise_rate": float(outcome[X.iloc[:, 2] == 0].mean()),
        "inflow_price_rise_rate": float(outcome[X.iloc[:, 3] == 1].mean()),
        "no_inflow_price_rise_rate": float(outcome[X.iloc[:, 3] == 0].mean()),
        "top_condition": str(max(condition_rates, key=condition_rates.get)),
        "top_condition_price_rise_rate": float(max(condition_rates.values())),
    })
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
