#!/usr/bin/env python3
"""Reproducible preprocessing, neural-network training, and CV for Pima diabetes."""

from __future__ import annotations

import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 0
INPUT_FILE = Path("PimaIndiansdiabetes.csv")
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def clean_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert invalid zero measurements and non-finite values to missing."""
    result = frame.loc[:, FEATURES].apply(pd.to_numeric, errors="coerce").copy()
    result = result.replace([np.inf, -np.inf], np.nan)
    for column in ZERO_IS_MISSING:
        result.loc[result[column] == 0, column] = np.nan
    return result


def make_model() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    solver="adam",
                    alpha=0.001,
                    learning_rate_init=0.01,
                    max_iter=1000,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=30,
                    random_state=SEED,
                ),
            ),
        ]
    )


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Required input not found: {INPUT_FILE}")

    raw = pd.read_csv(INPUT_FILE)
    expected = FEATURES + ["Outcome"]
    missing_columns = sorted(set(expected) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Input is missing required columns: {missing_columns}")
    raw = raw.loc[:, expected].copy()
    raw["Outcome"] = pd.to_numeric(raw["Outcome"], errors="coerce")
    if raw["Outcome"].isna().any() or not raw["Outcome"].isin([0, 1]).all():
        raise ValueError("Outcome must be complete and contain only 0 or 1")

    X = clean_features(raw)
    y = raw["Outcome"].astype(int)
    if X.isna().all().any():
        raise ValueError("At least one feature has no usable measurements")

    # Required portable deliverable: impute and standardize the complete feature
    # matrix, preserving Outcome in its original binary form.
    full_imputer = SimpleImputer(strategy="median")
    full_scaler = StandardScaler()
    X_imputed = full_imputer.fit_transform(X)
    X_scaled = full_scaler.fit_transform(X_imputed)
    prepared = pd.DataFrame(X_scaled, columns=FEATURES, index=raw.index)
    prepared["Outcome"] = y
    prepared.to_csv("preprocessed_data.csv", index=False)

    # Final deployable model is trained from preprocessed_data.csv as requested.
    preprocessed = pd.read_csv("preprocessed_data.csv")
    final_model = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=0.001,
        learning_rate_init=0.01,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=SEED,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        final_model.fit(preprocessed[FEATURES], preprocessed["Outcome"])
    convergence_warning = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    final_train_accuracy = accuracy_score(
        preprocessed["Outcome"], final_model.predict(preprocessed[FEATURES])
    )

    # Each fold learns its own imputation values and feature scaling from the
    # training partition, avoiding preprocessing leakage into the held-out fold.
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold_rows = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        model = make_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions = model.predict(X.iloc[test_idx])
        fold_rows.append(
            {
                "fold": int(fold),
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "accuracy": float(accuracy_score(y.iloc[test_idx], predictions)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y.iloc[test_idx], predictions)
                ),
            }
        )
    accuracy_table = pd.DataFrame(fold_rows)
    accuracy_table.to_csv("accuracy_results.csv", index=False)

    # Outcome-group descriptive comparisons and Welch tests use observed
    # measurements only (zero sentinels excluded).
    observed = raw[FEATURES].copy()
    for column in ZERO_IS_MISSING:
        observed.loc[observed[column] == 0, column] = np.nan
    group_stats: dict[str, dict[str, float]] = {}
    tested_features = ["Glucose", "BMI", "Age", "Pregnancies"]
    p_values = {}
    for feature in tested_features:
        group0 = observed.loc[y == 0, feature].dropna().astype(float)
        group1 = observed.loc[y == 1, feature].dropna().astype(float)
        group_stats[feature] = {
            "mean_no_diabetes": float(group0.mean()),
            "mean_diabetes": float(group1.mean()),
        }
        p_values[feature] = float(ttest_ind(group1, group0, equal_var=False).pvalue)

    # Rank features by absolute standardized difference in group means.
    effect_sizes = {}
    for feature in FEATURES:
        g0 = observed.loc[y == 0, feature].dropna().astype(float)
        g1 = observed.loc[y == 1, feature].dropna().astype(float)
        pooled_sd = np.sqrt((g0.var(ddof=1) + g1.var(ddof=1)) / 2)
        effect_sizes[feature] = float(abs(g1.mean() - g0.mean()) / pooled_sd)
    top_feature = max(FEATURES, key=lambda name: effect_sizes[name])

    results = {
        "n_patients": int(len(raw)),
        "n_features": int(len(FEATURES)),
        "n_missing_cells_after_sentinel_handling": int(X.isna().sum().sum()),
        "n_diabetes": int(y.sum()),
        "diabetes_prevalence": float(y.mean()),
        "cv_folds": int(len(fold_rows)),
        "mean_cv_accuracy": float(accuracy_table["accuracy"].mean()),
        "std_cv_accuracy": float(accuracy_table["accuracy"].std(ddof=1)),
        "mean_cv_balanced_accuracy": float(accuracy_table["balanced_accuracy"].mean()),
        "majority_class_baseline_accuracy": float(max(y.mean(), 1 - y.mean())),
        "final_training_accuracy": float(final_train_accuracy),
        "final_model_iterations": int(final_model.n_iter_),
        "convergence_warning": str(bool(convergence_warning)).lower(),
        "mean_glucose_no_diabetes": group_stats["Glucose"]["mean_no_diabetes"],
        "mean_glucose_diabetes": group_stats["Glucose"]["mean_diabetes"],
        "glucose_welch_p": p_values["Glucose"],
        "mean_age_no_diabetes": group_stats["Age"]["mean_no_diabetes"],
        "mean_age_diabetes": group_stats["Age"]["mean_diabetes"],
        "age_welch_p": p_values["Age"],
        "mean_bmi_no_diabetes": group_stats["BMI"]["mean_no_diabetes"],
        "mean_bmi_diabetes": group_stats["BMI"]["mean_diabetes"],
        "bmi_welch_p": p_values["BMI"],
        "mean_pregnancies_no_diabetes": group_stats["Pregnancies"]["mean_no_diabetes"],
        "mean_pregnancies_diabetes": group_stats["Pregnancies"]["mean_diabetes"],
        "pregnancies_welch_p": p_values["Pregnancies"],
        "top_associated_feature": str(top_feature),
        "top_feature_standardized_mean_difference": float(effect_sizes[top_feature]),
    }
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")

    summary = [
        "Pima Indians Diabetes Neural Network",
        "=======================================",
        f"Patients: {len(raw)} | Features: {len(FEATURES)} | Positive outcomes: {int(y.sum())}",
        f"Preprocessing: zero sentinels in {', '.join(ZERO_IS_MISSING)} treated as missing; median imputation; StandardScaler.",
        "Cross-validation preprocessing is fitted independently on each training fold.",
        "",
        "Model architecture",
        "- Input: 8 standardized clinical features",
        "- Dense hidden layers: 32 and 16 units, ReLU activation",
        "- Output: binary classifier (sigmoid-equivalent probability output)",
        "- Optimizer: Adam; alpha=0.001; learning_rate_init=0.01",
        "- Early stopping: enabled; validation_fraction=0.15; max_iter=1000",
        "- Random seed: 0",
        "",
        "Training summary",
        f"- Final model training accuracy: {final_train_accuracy:.4f}",
        f"- Final model iterations: {int(final_model.n_iter_)}",
        f"- Convergence warning: {'yes' if convergence_warning else 'no'}",
        f"- 10-fold mean accuracy: {accuracy_table['accuracy'].mean():.4f} (SD {accuracy_table['accuracy'].std(ddof=1):.4f})",
        f"- 10-fold mean balanced accuracy: {accuracy_table['balanced_accuracy'].mean():.4f}",
        f"- Majority-class accuracy baseline: {max(y.mean(), 1-y.mean()):.4f}",
        "",
        "See accuracy_results.csv for the fold-level metrics.",
    ]
    Path("model_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")

    Path("results").mkdir(exist_ok=True)
    final_text = [
        "Final Results: Pima Indians Diabetes Classification",
        "====================================================",
        f"The neural network achieved a mean 10-fold accuracy of {results['mean_cv_accuracy']:.3f} (SD {results['std_cv_accuracy']:.3f}) across {results['cv_folds']} stratified folds.",
        f"Mean balanced accuracy was {results['mean_cv_balanced_accuracy']:.3f}, compared with a majority-class baseline accuracy of {results['majority_class_baseline_accuracy']:.3f}.",
        f"The data contain {results['n_patients']} patients, with diabetes present in {results['diabetes_prevalence']:.1%} of records.",
        f"Among the measured features, {top_feature} had the largest absolute standardized difference in mean between outcome groups (standardized mean difference {effect_sizes[top_feature]:.3f}).",
        "Interpretation: cross-validation estimates generalization within this dataset; external validation is needed before clinical use.",
    ]
    Path("results/final_results.txt").write_text("\n".join(final_text) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
