#!/usr/bin/env python3
"""Reproducible Ames Housing analysis and price prediction pipeline."""
from pathlib import Path
import json
import os
import random
import warnings

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = Path(__file__).resolve().parent
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
warnings.filterwarnings("ignore", category=FutureWarning)


def welch_pvalue(a, b):
    """Two-sided Welch test; scipy is used when available, with a normal fallback."""
    try:
        from scipy.stats import ttest_ind
        return float(ttest_ind(a, b, equal_var=False, nan_policy="omit").pvalue)
    except ImportError:
        # Welch's statistic with a normal-tail approximation (scipy is normally present).
        from math import erf, sqrt
        a, b = np.asarray(a, float), np.asarray(b, float)
        va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
        se = sqrt(va / len(a) + vb / len(b))
        z = abs((np.mean(a) - np.mean(b)) / se)
        return float(1 - erf(z / sqrt(2)))


def main():
    train_path, test_path = BASE / "train.csv", BASE / "test.csv"
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    if "SalePrice" not in train or "SalePrice" in test:
        raise ValueError("Expected SalePrice in train.csv and no SalePrice in test.csv")

    y = train["SalePrice"].astype(float)
    feature_cols = [c for c in train.columns if c not in ("SalePrice", "Id")]
    x_train = train[feature_cols].copy()
    x_test = test[feature_cols].copy()
    numeric_cols = x_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    # Preserve missingness for numeric fields as indicator columns. Categorical NA
    # values that describe absent structures are labeled explicitly as "None".
    absence_categories = {
        "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
        "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
        "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature", "MasVnrType",
    }
    combined = pd.concat([x_train, x_test], ignore_index=True)
    train_medians = x_train[numeric_cols].median()
    for col in numeric_cols:
        combined[f"{col}_was_missing"] = combined[col].isna().astype("int8")
        combined[col] = combined[col].fillna(train_medians[col])
    for col in categorical_cols:
        combined[col] = combined[col].astype("object")
        combined[col] = combined[col].where(combined[col].notna(), "None" if col in absence_categories else "Missing")
        combined[col] = combined[col].astype(str)
    combined = combined.copy()
    combined.insert(0, "Id", pd.concat([train["Id"], test["Id"]], ignore_index=True).astype(int))
    combined.insert(1, "data_split", ["train"] * len(train) + ["test"] * len(test))
    combined["SalePrice"] = pd.concat([y, pd.Series(np.nan, index=test.index)], ignore_index=True)
    combined.to_csv(BASE / "cleaned_data.csv", index=False)

    # Log-price training reduces the influence of the right tail; predictions and
    # evaluation are converted back to dollars for interpretation.
    numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True))])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols),
    ])
    model = Pipeline([
        ("preprocess", preprocessor),
        ("regressor", ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=1, max_features=0.8,
            random_state=SEED, n_jobs=-1,
        )),
    ])
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_log = cross_val_predict(model, x_train, np.log1p(y), cv=folds, n_jobs=1, method="predict")
    oof_pred = np.maximum(0, np.expm1(oof_log))
    mae = float(mean_absolute_error(y, oof_pred))
    rmse = float(np.sqrt(mean_squared_error(y, oof_pred)))
    r2 = float(r2_score(y, oof_pred))
    log_rmse = float(np.sqrt(mean_squared_error(np.log1p(y), oof_log)))

    model.fit(x_train, np.log1p(y))
    test_pred = np.maximum(0, np.expm1(model.predict(x_test)))
    prediction_rows = pd.DataFrame({
        "Id": train["Id"].astype(int), "split": "train_oof",
        "actual_price": y.astype(float), "predicted_price": oof_pred,
    })
    prediction_rows["residual"] = prediction_rows["actual_price"] - prediction_rows["predicted_price"]
    test_rows = pd.DataFrame({
        "Id": test["Id"].astype(int), "split": "kaggle_test",
        "actual_price": np.nan, "predicted_price": test_pred, "residual": np.nan,
    })
    pd.concat([prediction_rows, test_rows], ignore_index=True).to_csv(BASE / "predicted_prices.csv", index=False)

    # Data-derived comparisons used in the report and machine-checkable claims.
    q_low = y[train["OverallQual"].between(1, 5)]
    q_high = y[train["OverallQual"].between(8, 10)]
    old = y[train["YearBuilt"] < 1980]
    new = y[train["YearBuilt"] >= 2000]
    no_garage = y[train["GarageCars"].fillna(0) == 0]
    garage = y[train["GarageCars"].fillna(0) >= 2]
    neighborhood_medians = train.groupby("Neighborhood")["SalePrice"].agg(["median", "count"])
    qualifying = neighborhood_medians[neighborhood_medians["count"] >= 10]
    top_neighborhood = str(qualifying["median"].idxmax())
    top_neighborhood_median = float(qualifying.loc[top_neighborhood, "median"])
    corr = float(train[["GrLivArea", "SalePrice"]].corr().iloc[0, 1])
    missing_cells = int(train[feature_cols].isna().sum().sum() + test[feature_cols].isna().sum().sum())

    results = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_features": int(len(feature_cols)),
        "missing_feature_cells_before_cleaning": missing_cells,
        "median_sale_price": float(y.median()),
        "mean_sale_price": float(y.mean()),
        "median_price_quality_low": float(q_low.median()),
        "median_price_quality_high": float(q_high.median()),
        "mean_price_quality_low": float(q_low.mean()),
        "mean_price_quality_high": float(q_high.mean()),
        "quality_low_n": int(len(q_low)),
        "quality_high_n": int(len(q_high)),
        "quality_welch_p": welch_pvalue(q_high, q_low),
        "median_price_built_before_1980": float(old.median()),
        "median_price_built_2000_or_later": float(new.median()),
        "mean_price_built_before_1980": float(old.mean()),
        "mean_price_built_2000_or_later": float(new.mean()),
        "built_before_1980_n": int(len(old)),
        "built_2000_or_later_n": int(len(new)),
        "built_period_welch_p": welch_pvalue(new, old),
        "median_price_no_garage": float(no_garage.median()),
        "median_price_garage_2plus_cars": float(garage.median()),
        "mean_price_no_garage": float(no_garage.mean()),
        "mean_price_garage_2plus_cars": float(garage.mean()),
        "no_garage_n": int(len(no_garage)),
        "garage_2plus_n": int(len(garage)),
        "garage_welch_p": welch_pvalue(garage, no_garage),
        "top_neighborhood": top_neighborhood,
        "top_neighborhood_median": top_neighborhood_median,
        "top_neighborhood_min_sales": int(10),
        "grlivarea_saleprice_correlation": corr,
        "cv_mae": mae,
        "cv_rmse": rmse,
        "cv_r2": r2,
        "cv_log_rmse": log_rmse,
    }
    with open(BASE / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, allow_nan=False)

    # One compiled figure, with the requested scatter, histogram, and box plots.
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, axs = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("Ames Housing: prices, property size, and model fit", fontsize=17, weight="bold")
    ax = axs[0, 0]
    ax.scatter(train["GrLivArea"], y, s=18, alpha=.5, color="#31688e", edgecolor="none")
    ax.set(title=f"Living area and sale price (r = {corr:.2f})", xlabel="Above-ground living area (sq ft)", ylabel="Sale price ($)")
    ax = axs[0, 1]
    ax.hist(y, bins=35, color="#4c956c", edgecolor="white")
    ax.axvline(y.median(), color="#b44b4b", linestyle="--", linewidth=1.5, label=f"Median ${y.median():,.0f}")
    ax.set(title="Sale price distribution", xlabel="Sale price ($)", ylabel="Number of homes")
    ax.legend(frameon=False)
    ax = axs[1, 0]
    quality_groups = [y[train["OverallQual"].between(a, b)] for a, b in [(1, 5), (6, 7), (8, 10)]]
    bp = ax.boxplot(quality_groups, tick_labels=["Quality 1–5", "Quality 6–7", "Quality 8–10"], patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], ["#9ecae1", "#6baed6", "#3182bd"]):
        patch.set_facecolor(color)
    ax.set(title="Sale price by overall quality", xlabel="Overall quality band", ylabel="Sale price ($)")
    ax.tick_params(axis="x", rotation=8)
    ax = axs[1, 1]
    ax.scatter(y, oof_pred, s=17, alpha=.48, color="#d07c2c", edgecolor="none")
    lowlim, highlim = 0, float(max(y.max(), oof_pred.max()))
    ax.plot([lowlim, highlim], [lowlim, highlim], color="#333333", linestyle="--", linewidth=1.3)
    ax.set(title=f"Five-fold out-of-fold predictions (RMSE ${rmse:,.0f})", xlabel="Actual sale price ($)", ylabel="Predicted sale price ($)")
    fig.savefig(BASE / "visualizations.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Self-contained multipage PDF; matplotlib's PDF backend is already required
    # for the static figures, avoiding a separate PDF package or network access.
    with PdfPages(BASE / "housing_prices_analysis_report.pdf") as pdf:
        cover, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis("off")
        ax.text(.08, .93, "Housing Prices Analysis", fontsize=24, weight="bold", transform=ax.transAxes)
        ax.text(.08, .885, "Ames residential property values | reproducible Kaggle train/test analysis", fontsize=11, color="#555", transform=ax.transAxes)
        summary = (
            f"\nExecutive summary\n\n"
            f"• The labeled dataset contains {len(train):,} homes; the Kaggle test file contains {len(test):,} homes without observed sale prices.\n\n"
            f"• Median observed sale price is ${y.median():,.0f}; the target distribution is right-skewed.\n\n"
            f"• Five-fold out-of-fold validation gives MAE ${mae:,.0f}, RMSE ${rmse:,.0f}, and R² {r2:.3f}. Predictions in the test split are forecasts, not evaluated actuals.\n\n"
            f"• Higher quality, newer construction, and larger living area align with higher observed prices in these data; these are associations, not causal effects.\n\n"
            f"Data coverage\n\n"
            f"Train: {len(train):,} rows × {train.shape[1]-1} input columns plus SalePrice. Test: {len(test):,} rows × {test.shape[1]} input columns. There are {missing_cells:,} missing feature cells across the two raw files. The Kaggle test file has no SalePrice labels, so accuracy is measured only from cross-validated training predictions.\n\n"
            f"Cleaning and preparation\n\n"
            f"The files were combined with a data_split indicator while retaining the original Id and SalePrice fields. Numeric feature gaps were filled using training-set medians and accompanied by missingness flags in cleaned_data.csv. Categorical gaps were labeled None for fields that describe absent structures (for example, garage, basement, pool, or alley features), and Missing otherwise. The target was not imputed. Id was retained for reporting but excluded from model features.\n\n"
            f"Modeling and evaluation\n\n"
            f"A scikit-learn pipeline imputes numeric values, one-hot encodes categorical variables, and fits an ExtraTreesRegressor (500 trees, max_features=0.8, random_state=0) to log1p(SalePrice). Five-fold shuffled cross-validation (seed 0) produces one out-of-fold prediction for every labeled home. Predictions are transformed back to dollars before computing MAE, RMSE, and R². The same estimator is then refit on all labeled data to forecast the Kaggle test rows.\n\n"
            f"Validation metrics\n\nMAE: ${mae:,.0f}    RMSE: ${rmse:,.0f}    R²: {r2:.3f}    Log-price RMSE: {log_rmse:.3f}\n\n"
            f"MAE is the typical absolute error; RMSE places greater weight on large errors. Cross-validation provides a more reliable estimate than training-set fit, but performance on a future market can differ from this historical sample."
        )
        ax.text(.08, .84, summary.replace("$", r"\$"), fontsize=10, va="top", linespacing=1.22, transform=ax.transAxes, wrap=True)
        pdf.savefig(cover, bbox_inches="tight")
        plt.close(cover)

        detail, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis("off")
        narrative = (
            "Findings and interpretation\n\n"
            f"Overall quality groups show a substantial observed price gradient: the median for quality 8–10 homes is ${q_high.median():,.0f} (n={len(q_high):,}), versus ${q_low.median():,.0f} for quality 1–5 homes (n={len(q_low):,}). The Welch comparison p-value is {results['quality_welch_p']:.3g}.\n\n"
            f"Homes built in 2000 or later have a median sale price of ${new.median():,.0f} (n={len(new):,}), compared with ${old.median():,.0f} for homes built before 1980 (n={len(old):,}); Welch p={results['built_period_welch_p']:.3g}. This descriptive period comparison does not isolate the effect of age from differences in quality, size, location, and other features.\n\n"
            f"Homes with garages for at least two cars have a median price of ${garage.median():,.0f} (n={len(garage):,}), versus ${no_garage.median():,.0f} for homes with no garage (n={len(no_garage):,}); Welch p={results['garage_welch_p']:.3g}. The relationship may reflect other property differences.\n\n"
            f"Among neighborhoods with at least 10 labeled sales, {top_neighborhood} has the highest median sale price (${top_neighborhood_median:,.0f}). Neighborhood groups differ in sample size and composition, so this ranking is descriptive. Above-ground living area and sale price have Pearson correlation r={corr:.3f}.\n\n"
            "How to use the outputs\n\n"
            "cleaned_data.csv contains both original splits after imputation and missingness annotation. predicted_prices.csv contains out-of-fold estimates and actual prices for training rows, plus final-model forecasts for test rows; actual_price and residual are blank for Kaggle test rows because labels were not supplied. model_evaluation_metrics.csv records the cross-validated metrics and their evaluation scope. visualizations.png compiles the exploratory plots and validation fit. This PDF includes those visuals on the next page.\n\n"
            "Limitations\n\n"
            "This dataset records historical Ames sales and is not a current-market valuation feed. The random folds share the same source population and do not measure geographic or future-period transfer. Extreme sale prices can dominate RMSE. The Kaggle test labels are unavailable, so their true prediction error cannot be computed here."
        )
        ax.text(.08, .94, narrative.replace("$", r"\$"), fontsize=11, va="top", linespacing=1.28, transform=ax.transAxes, wrap=True)
        pdf.savefig(detail, bbox_inches="tight")
        plt.close(detail)
        image = plt.imread(BASE / "visualizations.png")
        chartpage, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.imshow(image)
        ax.axis("off")
        pdf.savefig(chartpage, bbox_inches="tight")
        plt.close(chartpage)

    metrics = pd.DataFrame([
        {"metric": "MAE", "value": mae, "units": "USD", "evaluation": "5-fold out-of-fold predictions on train.csv"},
        {"metric": "RMSE", "value": rmse, "units": "USD", "evaluation": "5-fold out-of-fold predictions on train.csv"},
        {"metric": "R2", "value": r2, "units": "unitless", "evaluation": "5-fold out-of-fold predictions on train.csv"},
        {"metric": "log_price_RMSE", "value": log_rmse, "units": "log1p(USD)", "evaluation": "5-fold out-of-fold predictions on train.csv"},
    ])
    metrics.to_csv(BASE / "model_evaluation_metrics.csv", index=False)
    print(json.dumps({"outputs": ["cleaned_data.csv", "predicted_prices.csv", "model_evaluation_metrics.csv", "visualizations.png", "housing_prices_analysis_report.pdf", "results.json"], "metrics": {"MAE": mae, "RMSE": rmse, "R2": r2}}, indent=2))


if __name__ == "__main__":
    main()
