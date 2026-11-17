"""Reproducible sales-data cleaning pipeline and summary calculations."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.preprocessing import LabelEncoder


ROOT = Path(__file__).resolve().parent


def welch_pvalue(frame: pd.DataFrame, group_col: str, value_col: str,
                 group_a: int, group_b: int) -> float:
    a = frame.loc[frame[group_col] == group_a, value_col].dropna().to_numpy()
    b = frame.loc[frame[group_col] == group_b, value_col].dropna().to_numpy()
    return float(ttest_ind(a, b, equal_var=False).pvalue)


def main() -> None:
    df = pd.read_csv(ROOT / "data.csv")

    # 1. Impute missing revenue with the observed median.
    missing_revenue_count = int(df["Revenue"].isna().sum())
    revenue_median = float(df["Revenue"].median())
    step1 = df.copy()
    step1["Revenue"] = step1["Revenue"].fillna(revenue_median)
    step1.to_csv(ROOT / "step1_imputed_revenue.csv", index=False)

    # 2. Winsorize Quantity and Revenue at their 1st and 99th percentiles.
    step2 = pd.read_csv(ROOT / "step1_imputed_revenue.csv")
    clip_limits = {}
    for column in ("Quantity", "Revenue"):
        lower = float(step2[column].quantile(0.01))
        upper = float(step2[column].quantile(0.99))
        clip_limits[column] = (lower, upper)
        step2[column] = step2[column].clip(lower=lower, upper=upper)
    step2.to_csv(ROOT / "step2_replaced_outliers.csv", index=False)

    # Save useful group summaries before the two columns are standardized.
    store_revenue_means = step2.groupby("StoreID")["Revenue"].mean()
    top_revenue_store_id = int(store_revenue_means.idxmax())
    top_revenue_store = f"Store {top_revenue_store_id}"
    store4_mean = float(store_revenue_means.loc[4])
    store1_mean = float(store_revenue_means.loc[1])
    store5_mean = float(store_revenue_means.loc[5])
    p_store4_vs_store1 = welch_pvalue(step2, "StoreID", "Revenue", 4, 1)
    p_store4_vs_store5 = welch_pvalue(step2, "StoreID", "Revenue", 4, 5)

    # 3. Z-score normalization uses population standard deviation (ddof=0).
    step3 = pd.read_csv(ROOT / "step2_replaced_outliers.csv")
    for column in ("Quantity", "Revenue"):
        mean = step3[column].mean()
        std = step3[column].std(ddof=0)
        step3[column] = (step3[column] - mean) / std
    step3.to_csv(ROOT / "step3_normalized_data.csv", index=False)

    # 4. Parse dates and emit the CSV in a consistent ISO date representation.
    step4 = pd.read_csv(ROOT / "step3_normalized_data.csv")
    step4["SaleDate"] = pd.to_datetime(step4["SaleDate"], errors="raise")
    step4.to_csv(ROOT / "step4_formatted_dates.csv", index=False,
                 date_format="%Y-%m-%d")

    # 5. Fit a distinct label encoder for each identifier column.
    final_df = pd.read_csv(ROOT / "step4_formatted_dates.csv")
    for column in ("ProductID", "StoreID"):
        encoder = LabelEncoder()
        final_df[column] = encoder.fit_transform(final_df[column].astype(str))
    final_df.to_csv(ROOT / "final_cleaned_data.csv", index=False)

    results = {
        "n_transactions": int(len(df)),
        "n_missing_revenue_imputed": missing_revenue_count,
        "revenue_store4_mean": store4_mean,
        "revenue_store1_mean": store1_mean,
        "p_revenue_store4_vs_store1": p_store4_vs_store1,
        "revenue_store5_mean": store5_mean,
        "p_revenue_store4_vs_store5": p_store4_vs_store5,
        "top_revenue_store": str(top_revenue_store),
        "quantity_clip_lower": float(clip_limits["Quantity"][0]),
        "quantity_clip_upper": float(clip_limits["Quantity"][1]),
        "revenue_clip_lower": float(clip_limits["Revenue"][0]),
        "revenue_clip_upper": float(clip_limits["Revenue"][1]),
        "quantity_zscore_mean": float(step3["Quantity"].mean()),
        "revenue_zscore_mean": float(step3["Revenue"].mean()),
    }
    with (ROOT / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
