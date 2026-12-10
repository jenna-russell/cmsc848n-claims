"""Reproducible EDA, feature processing, regression, and evaluation.

Run this script from the directory containing data.csv. It writes:
  * eda_results.csv: descriptive statistics and missing-value counts
  * processed_features.csv: selected, standardized predictors plus the target
  * success_rate_model.pkl: a fitted sklearn regression pipeline and metadata
  * model_evaluation_results.csv: holdout predictions and error measures
  * results.json: data-derived values used by report.json

The outcome in the supplied data is a continuous admission probability, so the
model is a regression model. The data do not include actual application
decisions; predictions therefore estimate the supplied "Chance of Admit"
measure, not a verified real-world application success rate.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib


SEED = 0
INPUT_PATH = Path("data.csv")
TARGET_COLUMN = "Chance of Admit"
ID_COLUMN = "Serial No."


def normalized_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Trim header whitespace so the script tolerates harmless CSV variants."""
    result = frame.copy()
    result.columns = [str(name).strip() for name in result.columns]
    return result


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Required input file not found: {INPUT_PATH}")

    data = normalized_column_names(pd.read_csv(INPUT_PATH))
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Input must contain target column {TARGET_COLUMN!r}")

    # EDA: one row per numeric field, with familiar distribution summaries.
    numeric = data.select_dtypes(include=[np.number])
    eda = numeric.describe().T.rename_axis("variable").reset_index()
    eda["missing_count"] = [int(data[column].isna().sum()) for column in eda["variable"]]
    eda["missing_pct"] = [
        float(100.0 * data[column].isna().mean()) for column in eda["variable"]
    ]
    eda.to_csv("eda_results.csv", index=False)

    # Feature selection: exclude the row identifier and use only numeric
    # predictors. Selection is learned inside each training fold in the model.
    feature_columns = [
        column for column in data.select_dtypes(include=[np.number]).columns
        if column not in {TARGET_COLUMN, ID_COLUMN}
    ]
    if not feature_columns:
        raise ValueError("No numeric predictor columns remain after excluding ID and target")
    X = data[feature_columns].replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]
    if len(y) < 5:
        raise ValueError("At least five rows with a valid target are required")

    # Keep at least one feature and never request more than are available.
    k_features = min(6, len(feature_columns))
    model_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(score_func=f_regression, k=k_features)),
            ("scaler", StandardScaler()),
            ("regressor", RandomForestRegressor(
                n_estimators=400,
                min_samples_leaf=2,
                random_state=SEED,
                n_jobs=-1,
            )),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED
    )
    evaluation_pipeline = Pipeline(model_pipeline.steps)
    evaluation_pipeline.fit(X_train, y_train)
    predicted = evaluation_pipeline.predict(X_test)
    mae = float(mean_absolute_error(y_test, predicted))
    rmse = float(np.sqrt(mean_squared_error(y_test, predicted)))
    r2 = float(r2_score(y_test, predicted))

    eval_rows = pd.DataFrame({
        "source_row_index": X_test.index.astype(int),
        "actual_chance_of_admit": y_test.to_numpy(dtype=float),
        "predicted_chance_of_admit": predicted.astype(float),
    }).sort_values("source_row_index")
    eval_rows["absolute_error"] = (
        eval_rows["actual_chance_of_admit"] - eval_rows["predicted_chance_of_admit"]
    ).abs()
    eval_rows["squared_error"] = (
        eval_rows["actual_chance_of_admit"] - eval_rows["predicted_chance_of_admit"]
    ) ** 2
    # Repeat summary metrics on each prediction row so the CSV is self-contained.
    eval_rows["holdout_mae"] = mae
    eval_rows["holdout_rmse"] = rmse
    eval_rows["holdout_r2"] = r2
    eval_rows.to_csv("model_evaluation_results.csv", index=False)

    # Export the selected, standardized feature matrix for inspection. This
    # separate full-data transform is descriptive; holdout metrics above come
    # only from the training-fitted pipeline.
    full_imputer = SimpleImputer(strategy="median")
    imputed = full_imputer.fit_transform(X)
    full_selector = SelectKBest(score_func=f_regression, k=k_features)
    selected = full_selector.fit_transform(imputed, y)
    selected_names = [
        name for name, keep in zip(feature_columns, full_selector.get_support()) if keep
    ]
    full_scaler = StandardScaler()
    standardized = full_scaler.fit_transform(selected)
    processed = pd.DataFrame(standardized, columns=selected_names, index=X.index)
    processed.insert(0, "source_row_index", X.index.astype(int))
    processed[TARGET_COLUMN] = y.to_numpy(dtype=float)
    processed.to_csv("processed_features.csv", index=False)

    # Refit the final deliverable on all available labeled rows.
    model_pipeline.fit(X, y)
    joblib.dump(
        {
            "model": model_pipeline,
            "feature_columns": feature_columns,
            "target_column": TARGET_COLUMN,
            "selected_feature_count": int(k_features),
            "seed": SEED,
        },
        "success_rate_model.pkl",
    )

    # Group comparisons used in the report. Welch's t-test is used because it
    # does not assume equal variance between the two groups.
    research = pd.to_numeric(data["Research"], errors="coerce") if "Research" in data else None
    if research is None:
        raise ValueError("Report comparisons require the Research column")
    target_for_stats = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    research_yes = target_for_stats[(research == 1) & target_for_stats.notna()]
    research_no = target_for_stats[(research == 0) & target_for_stats.notna()]
    if research_yes.empty or research_no.empty:
        raise ValueError("Research comparison requires observations in both 0 and 1 groups")

    def split_at_median(column: str) -> tuple[pd.Series, pd.Series, float]:
        values = pd.to_numeric(data[column], errors="coerce")
        threshold = float(values.median())
        high = target_for_stats[(values > threshold) & target_for_stats.notna()]
        low = target_for_stats[(values <= threshold) & target_for_stats.notna()]
        if high.empty or low.empty:
            raise ValueError(f"Median split for {column!r} must produce two nonempty groups")
        return high, low, threshold

    gre_high, gre_low, gre_median = split_at_median("GRE Score")
    toefl_high, toefl_low, toefl_median = split_at_median("TOEFL Score")

    rating_means = data.assign(_target=target_for_stats).groupby("University Rating")["_target"].mean().dropna()
    if rating_means.empty:
        raise ValueError("University Rating must have at least one nonmissing category")
    top_rating = str(rating_means.idxmax())

    results = {
        "n_applicants": int(len(y)),
        "mean_chance_research": float(research_yes.mean()),
        "mean_chance_no_research": float(research_no.mean()),
        "research_welch_p": float(ttest_ind(research_yes, research_no, equal_var=False).pvalue),
        "gre_median": float(gre_median),
        "mean_chance_high_gre": float(gre_high.mean()),
        "mean_chance_low_gre": float(gre_low.mean()),
        "gre_welch_p": float(ttest_ind(gre_high, gre_low, equal_var=False).pvalue),
        "toefl_median": float(toefl_median),
        "mean_chance_high_toefl": float(toefl_high.mean()),
        "mean_chance_low_toefl": float(toefl_low.mean()),
        "toefl_welch_p": float(ttest_ind(toefl_high, toefl_low, equal_var=False).pvalue),
        "top_university_rating": top_rating,
        "top_rating_mean_chance": float(rating_means.loc[float(top_rating)] if top_rating.replace('.', '', 1).isdigit() else rating_means.loc[top_rating]),
        "holdout_mae": mae,
        "holdout_rmse": rmse,
        "holdout_r2": r2,
    }
    with open("results.json", "w", encoding="utf-8") as result_file:
        json.dump(results, result_file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
