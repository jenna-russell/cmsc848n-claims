#!/usr/bin/env python3
"""Reproducible IBM HR attrition analysis and Random Forest model."""
from __future__ import annotations

import json
import os
import random
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ibm_hr_attrition_mplconfig")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             RocCurveDisplay)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

SEED = 0
ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
for folder in ("data", "results", "models", "reports", "figures"):
    (ROOT / folder).mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
warnings.filterwarnings("ignore", category=UserWarning)


def safe_rate(frame: pd.DataFrame) -> float:
    return float(frame["Attrition"].eq("Yes").mean()) if len(frame) else float("nan")


def main() -> None:
    raw = pd.read_csv(INPUT)
    n_rows, n_cols = raw.shape
    missing_cells = int(raw.isna().sum().sum())
    duplicate_rows = int(raw.duplicated().sum())
    # Mark impossible values using documented IBM HR field ranges. IQR flags are
    # retained as diagnostics; valid high/low observations are not dropped.
    domain_ranges = {
        "Age": (18, 100), "Education": (1, 5), "EnvironmentSatisfaction": (1, 4),
        "JobInvolvement": (1, 4), "JobLevel": (1, 5), "JobSatisfaction": (1, 4),
        "PerformanceRating": (1, 5), "RelationshipSatisfaction": (1, 4),
        "WorkLifeBalance": (1, 4), "StockOptionLevel": (0, 3),
        "TrainingTimesLastYear": (0, 10), "YearsAtCompany": (0, 100),
        "YearsInCurrentRole": (0, 100), "YearsSinceLastPromotion": (0, 100),
        "YearsWithCurrManager": (0, 100), "TotalWorkingYears": (0, 100),
        "NumCompaniesWorked": (0, 50), "DistanceFromHome": (1, 100),
    }
    invalid_values = 0
    for col, (lo, hi) in domain_ranges.items():
        if col in raw:
            invalid_values += int((~raw[col].between(lo, hi)).sum())
    iqr_outlier_cells = 0
    for col in raw.select_dtypes(include=np.number):
        q1, q3 = raw[col].quantile([.25, .75])
        spread = q3 - q1
        if spread:
            iqr_outlier_cells += int(((raw[col] < q1 - 1.5 * spread) |
                                      (raw[col] > q3 + 1.5 * spread)).sum())

    # Drop exact duplicate records if present. Preserve ordinary valid extreme
    # values; the imputers in the model pipeline handle any missing cells.
    data = raw.drop_duplicates().copy()
    target = data.pop("Attrition").map({"No": 0, "Yes": 1})
    if target.isna().any():
        raise ValueError("Attrition contains values other than No/Yes")
    ids = data["EmployeeNumber"].astype(int) if "EmployeeNumber" in data else pd.Series(data.index, index=data.index)

    # Remove constant administrative columns and record identifiers. Add tenure
    # relationships that capture career progression and manager continuity.
    if {"TotalWorkingYears", "YearsAtCompany"} <= set(data):
        data["CareerYearsBeforeCompany"] = (data["TotalWorkingYears"] - data["YearsAtCompany"]).clip(lower=0)
    if {"YearsAtCompany", "YearsInCurrentRole"} <= set(data):
        data["YearsInCurrentRoleShare"] = data["YearsInCurrentRole"] / data["YearsAtCompany"].replace(0, np.nan)
    if {"YearsAtCompany", "YearsWithCurrManager"} <= set(data):
        data["ManagerTenureShare"] = data["YearsWithCurrManager"] / data["YearsAtCompany"].replace(0, np.nan)
    if {"YearsAtCompany", "YearsSinceLastPromotion"} <= set(data):
        data["PromotionWaitShare"] = data["YearsSinceLastPromotion"] / data["YearsAtCompany"].replace(0, np.nan)
    drop_cols = [c for c in ("EmployeeNumber", "EmployeeCount", "Over18", "StandardHours") if c in data]
    data = data.drop(columns=drop_cols)
    constant_cols = [c for c in data if data[c].nunique(dropna=False) <= 1]
    data = data.drop(columns=constant_cols)

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        data, target, ids, test_size=.20, random_state=SEED, stratify=target
    )
    # Deliver clean, engineered, human-readable split files; missing values are
    # imputed inside the fit-only modeling pipeline to prevent leakage.
    train_export, test_export = X_train.copy(), X_test.copy()
    train_export.insert(0, "EmployeeNumber", id_train.values)
    train_export["Attrition"] = y_train.map({0: "No", 1: "Yes"}).values
    test_export.insert(0, "EmployeeNumber", id_test.values)
    test_export["Attrition"] = y_test.map({0: "No", 1: "Yes"}).values
    train_export.to_csv(ROOT / "data/train_set.csv", index=False)
    test_export.to_csv(ROOT / "data/test_set.csv", index=False)

    numeric = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X_train.columns if c not in numeric]
    numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                             ("scale", StandardScaler())])
    categorical_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)])
    pipe = Pipeline([("prep", prep), ("rf", RandomForestClassifier(random_state=SEED,
                                                                      class_weight="balanced_subsample",
                                                                      n_jobs=-1))])
    params = {
        "rf__n_estimators": [200, 350, 500],
        "rf__max_depth": [None, 6, 10, 16],
        "rf__min_samples_split": [2, 5, 10],
        "rf__min_samples_leaf": [1, 2, 4],
        "rf__max_features": ["sqrt", .5],
    }
    search = RandomizedSearchCV(pipe, params, n_iter=18, scoring="roc_auc", cv=4,
                                random_state=SEED, n_jobs=-1, refit=True, verbose=0)
    search.fit(X_train, y_train)
    model = search.best_estimator_
    pred = model.predict(X_test).astype(int)
    prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
    }
    pred_df = pd.DataFrame({"EmployeeNumber": id_test.values,
                            "actual_attrition": y_test.map({0: "No", 1: "Yes"}).values,
                            "predicted_attrition": pd.Series(pred, index=y_test.index).map({0: "No", 1: "Yes"}).values,
                            "attrition_probability": prob})
    pred_df.to_csv(ROOT / "results/predictions.csv", index=False)
    pd.DataFrame([metrics]).to_csv(ROOT / "results/evaluation_metrics.csv", index=False)
    joblib.dump(model, ROOT / "models/random_forest_model.pkl")

    # Feature importances are taken from the fitted, one-hot encoded forest.
    names = model.named_steps["prep"].get_feature_names_out()
    imps = model.named_steps["rf"].feature_importances_
    importance = pd.DataFrame({"feature": names, "importance": imps}).sort_values("importance", ascending=False)
    importance.to_csv(ROOT / "results/feature_importance.csv", index=False)
    top = importance.iloc[0]

    # Group comparisons describe observed associations, not causal effects.
    group_rates: dict[str, float] = {}
    group_p: dict[str, float] = {}
    def compare(col: str, left: str, right: str, prefix: str) -> None:
        a = raw.loc[raw[col].astype(str).eq(left), "Attrition"]
        b = raw.loc[raw[col].astype(str).eq(right), "Attrition"]
        group_rates[f"{prefix}_{left.lower().replace(' ', '_')}_rate"] = safe_rate(pd.DataFrame({"Attrition": a}))
        group_rates[f"{prefix}_{right.lower().replace(' ', '_')}_rate"] = safe_rate(pd.DataFrame({"Attrition": b}))
        tab = pd.crosstab(raw[col].astype(str).isin([left, right]).map({True: "selected", False: "other"}), raw["Attrition"])
        # Explicit two-category contingency table to compare the named groups.
        tab = pd.crosstab(raw.loc[raw[col].astype(str).isin([left, right]), col], raw.loc[raw[col].astype(str).isin([left, right]), "Attrition"]).reindex(index=[left, right], columns=["No", "Yes"], fill_value=0)
        group_p[f"{prefix}_chi2_p"] = float(chi2_contingency(tab, correction=False).pvalue)
    compare("OverTime", "Yes", "No", "overtime")
    compare("MaritalStatus", "Single", "Married", "marital")
    compare("Department", "Sales", "Research & Development", "department")
    rates_df = raw.groupby("Department", dropna=False)["Attrition"].apply(lambda s: float(s.eq("Yes").mean()))
    highest_dept = str(rates_df.idxmax())
    results = {
        "n_employees": int(len(raw)), "n_features_model": int(data.shape[1]),
        "missing_cells": int(missing_cells), "duplicate_rows": int(duplicate_rows),
        "invalid_domain_values": int(invalid_values), "iqr_outlier_cells": int(iqr_outlier_cells),
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "attrition_rate": float(raw["Attrition"].eq("Yes").mean()),
        "test_accuracy": metrics["accuracy"], "test_precision": metrics["precision"],
        "test_recall": metrics["recall"], "test_f1": metrics["f1_score"],
        "test_roc_auc": metrics["roc_auc"], "best_cv_roc_auc": float(search.best_score_),
        "best_parameters": str(search.best_params_),
        "top_feature": str(top["feature"]), "top_feature_importance": float(top["importance"]),
        "highest_attrition_department": highest_dept,
        "highest_department_attrition_rate": float(rates_df.loc[highest_dept]),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        **group_rates, **group_p,
    }
    with (ROOT / "results.json").open("w") as f:
        json.dump({k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else str(v) if isinstance(v, np.str_) else v)
                   for k, v in results.items()}, f, indent=2, allow_nan=False)
        f.write("\n")

    # Figures
    fig, ax = plt.subplots(figsize=(9, 6))
    top_imp = importance.head(15).sort_values("importance")
    ax.barh(top_imp["feature"].str.replace(r"^(num|cat)__", "", regex=True), top_imp["importance"], color="#277da1")
    ax.set(title="Top Random Forest feature importances", xlabel="Impurity-based importance", ylabel="")
    fig.tight_layout(); fig.savefig(ROOT / "figures/feature_importance.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    RocCurveDisplay.from_predictions(y_test, prob, ax=ax, name=f"Random Forest (AUC={metrics['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_title("Test-set ROC curve"); ax.legend(loc="lower right"); fig.tight_layout()
    fig.savefig(ROOT / "figures/roc_curve.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No", "Yes"], yticklabels=["No", "Yes"],
           xlabel="Predicted attrition", ylabel="Actual attrition", title="Test-set confusion matrix")
    for (i, j), val in np.ndenumerate(cm): ax.text(j, i, str(int(val)), ha="center", va="center", color="black", fontsize=13)
    fig.colorbar(im, ax=ax, label="Employees"); fig.tight_layout()
    fig.savefig(ROOT / "figures/confusion_matrix.png", dpi=170); plt.close(fig)

    # A readable, self-contained four-page PDF report.
    with PdfPages(ROOT / "reports/model_report.pdf") as pdf:
        def page(title: str, lines: list[str], image_path: Path | None = None) -> None:
            fig = plt.figure(figsize=(8.27, 11.69)); fig.text(.08, .94, title, fontsize=18, weight="bold", va="top")
            y = .88
            for line in lines:
                fig.text(.08, y, line, fontsize=10.5, va="top", wrap=True); y -= .045 if len(line) < 110 else .065
            if image_path:
                ax = fig.add_axes([.12, .12, .76, max(.25, y-.12)])
                ax.imshow(plt.imread(image_path)); ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        page("Employee attrition prediction", [
            f"IBM HR Analytics Employee Attrition & Performance data: {n_rows:,} employees and {n_cols:,} source columns.",
            f"Observed attrition prevalence is {results['attrition_rate']:.1%}; the stratified holdout contains {len(X_test)} employees.",
            f"On the holdout, the tuned Random Forest achieved accuracy {metrics['accuracy']:.3f}, precision {metrics['precision']:.3f}, recall {metrics['recall']:.3f}, F1 {metrics['f1_score']:.3f}, and ROC-AUC {metrics['roc_auc']:.3f}.",
            "Purpose: rank employees for careful, supportive retention review. Predictions indicate risk patterns in this dataset and do not establish why an employee may leave.",
        ])
        page("Data review and preprocessing", [
            f"The source has {missing_cells} missing cells, {duplicate_rows} exact duplicate rows, and {invalid_values} values outside the checked plausible ranges.",
            f"An IQR scan flagged {iqr_outlier_cells} numeric cells; these were retained because plausible extremes are not automatically data errors.",
            "Exact duplicate rows are removed if present. Missing numeric values are median-imputed and missing categorical values use the most frequent category within a training-fold pipeline.",
            "EmployeeNumber and constant administrative columns (EmployeeCount, Over18, StandardHours where present) are excluded from predictors. The split is stratified 80/20 with random seed 0.",
            "Numeric inputs are standardized and categorical inputs are one-hot encoded. Tenure features capture prior-career years and relative time in role, with missing ratios handled by the numeric imputer.",
            "Class imbalance is handled with Random Forest class_weight='balanced_subsample'; this keeps minority-class examples in training without synthesizing employees.",
        ])
        page("Model selection and diagnostic plots", [
            f"RandomizedSearchCV evaluated 18 seeded parameter combinations using 4-fold cross-validation and ROC-AUC; best mean CV ROC-AUC was {search.best_score_:.3f}.",
            f"Selected parameters: {search.best_params__str__ if hasattr(search, 'best_params__str__') else str(search.best_params_)}.",
            f"The highest impurity-based importance was {str(top['feature'])} ({float(top['importance']):.3f}); importance is a model association, not a causal effect.",
            "ROC curve and confusion matrix use the untouched stratified holdout set. The default classification threshold is 0.50.",
        ], ROOT / "figures/feature_importance.png")
        page("Performance, implications, and limitations", [
            f"Holdout confusion counts: {int(cm[0,0])} true negatives, {int(cm[0,1])} false positives, {int(cm[1,0])} false negatives, and {int(cm[1,1])} true positives.",
            f"Overtime attrition rates were {group_rates['overtime_yes_rate']:.1%} for employees reporting overtime and {group_rates['overtime_no_rate']:.1%} for those not reporting overtime (chi-square p={group_p['overtime_chi2_p']:.3g}).",
            f"Among departments, {highest_dept} had the highest observed attrition rate ({rates_df.loc[highest_dept]:.1%}). These are descriptive associations.",
            "Business use: combine risk flags with voluntary conversations and review workload, flexibility, growth, and manager support. Avoid using the score as a sole basis for employment decisions.",
            "Limitations: this is a small, historical IBM sample; it may not reflect current workforce patterns. Class weighting and the 0.50 threshold do not encode the relative costs of missed attrition versus unnecessary outreach. Validate calibration, subgroup error rates, and utility before operational use.",
        ], ROOT / "figures/roc_curve.png")
        page("Confusion matrix", ["Rows are actual outcomes and columns are predictions; the positive class is Attrition=Yes."], ROOT / "figures/confusion_matrix.png")


if __name__ == "__main__":
    main()
