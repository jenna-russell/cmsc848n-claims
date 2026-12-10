"""Reproducible Naive Bayes analysis for the income classification dataset."""
from pathlib import Path
import json
import pickle
import random
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, LeaveOneOut, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "Bayesian_Dataset_train.csv"
TEST_PATH = ROOT / "Bayesian_Dataset_test.csv"
LABEL = "标签"
NUMERIC = ["年纪", "家庭收入"]


def load_clean(path):
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    if LABEL not in df.columns:
        # The task contract defines the final column as the binary label.
        df = df.rename(columns={df.columns[-1]: LABEL})
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip().replace({"": np.nan, "?": np.nan})
    for c in NUMERIC + [LABEL]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df[LABEL] = df[LABEL].replace({"<=50K": 0, ">50K": 1, "0": 0, "1": 1})
    df[LABEL] = pd.to_numeric(df[LABEL], errors="coerce")
    df = df.dropna(subset=[LABEL]).copy()
    df[LABEL] = df[LABEL].astype(int)
    return df


def make_model(feature_columns):
    numeric = [c for c in NUMERIC if c in feature_columns]
    categorical = [c for c in feature_columns if c not in numeric]
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("bin", KBinsDiscretizer(n_bins=5, encode="onehot", strategy="quantile", subsample=None)),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])
    return Pipeline([("preprocess", prep), ("classifier", MultinomialNB(alpha=1.0))])


def metrics(y, pred, prob):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_score": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else float("nan"),
    }


def group_rate(df, col, value):
    part = df[df[col].astype(str) == str(value)]
    return float(part[LABEL].mean()) if len(part) else float("nan")


def p_for_difference(df, col, a, b):
    subset = df[df[col].astype(str).isin([str(a), str(b)])]
    table = pd.crosstab(subset[col].astype(str), subset[LABEL])
    if table.shape != (2, 2):
        return 1.0
    return float(chi2_contingency(table, correction=True)[1])


def main():
    train = load_clean(TRAIN_PATH)
    test = load_clean(TEST_PATH)
    features = [c for c in train.columns if c != LABEL]
    # Keep only columns present in both input files.
    features = [c for c in features if c in test.columns]
    train = train[features + [LABEL]]
    test = test[features + [LABEL]]
    X_train, y_train = train[features], train[LABEL].to_numpy()
    X_test, y_test = test[features], test[LABEL].to_numpy()

    # Required intermediate artifact: cleaned training table used for modeling.
    train.to_csv(ROOT / "preprocessed_data.csv", index=False)
    # Train from the generated preprocessing artifact as specified.
    train = pd.read_csv(ROOT / "preprocessed_data.csv")
    features = [c for c in train.columns if c != LABEL]
    X_train, y_train = train[features], train[LABEL].to_numpy()
    model = make_model(features)
    model.fit(X_train, y_train)
    with open(ROOT / "naive_bayes_model.pkl", "wb") as f:
        pickle.dump(model, f)

    eval_rows = []
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)
    test_metrics = metrics(y_test, test_pred, test_prob)
    eval_rows.append({"evaluation": "held_out_test", "n_samples": int(len(y_test)), **test_metrics})

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv_prob = cross_val_predict(make_model(features), X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        loo_prob = cross_val_predict(make_model(features), X_train, y_train, cv=LeaveOneOut(), method="predict_proba", n_jobs=-1)[:, 1]
    cv_metrics = metrics(y_train, (cv_prob >= 0.5).astype(int), cv_prob)
    loo_metrics = metrics(y_train, (loo_prob >= 0.5).astype(int), loo_prob)
    eval_rows.extend([
        {"evaluation": "stratified_5_fold_cv", "n_samples": int(len(y_train)), **cv_metrics},
        {"evaluation": "leave_one_out_cv", "n_samples": int(len(y_train)), **loo_metrics},
    ])
    pd.DataFrame(eval_rows).to_csv(ROOT / "evaluation_results.csv", index=False)

    # Descriptive association summaries on the training set.
    workplace_col, marital_col, occupation_col = "工作地点", "婚姻状况", "工作性质"
    wp_rates = train.groupby(workplace_col)[LABEL].mean()
    top_wp = str(wp_rates.idxmax())
    results = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "positive_share_train": float(y_train.mean()),
        "test_accuracy": test_metrics["accuracy"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1_score": test_metrics["f1_score"],
        "test_roc_auc": test_metrics["roc_auc"],
        "cv5_accuracy": cv_metrics["accuracy"],
        "loo_accuracy": loo_metrics["accuracy"],
        "rural_positive_rate": group_rate(train, workplace_col, "Rural"),
        "urban_positive_rate": group_rate(train, workplace_col, "Urban"),
        "rural_urban_rate_p": p_for_difference(train, workplace_col, "Rural", "Urban"),
        "married_positive_rate": group_rate(train, marital_col, "Married"),
        "single_positive_rate": group_rate(train, marital_col, "Single"),
        "private_positive_rate": group_rate(train, occupation_col, "Private"),
        "government_positive_rate": group_rate(train, occupation_col, "Government"),
        "highest_workplace_income_group": top_wp,
        "highest_workplace_positive_rate": float(wp_rates.max()),
    }
    with open(ROOT / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
