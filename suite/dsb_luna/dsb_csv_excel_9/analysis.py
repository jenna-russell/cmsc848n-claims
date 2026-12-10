"""Calculate latest-day strong-stock signals and industry counts."""
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd

random.seed(0)
np.random.seed(0)

ROOT = Path(__file__).resolve().parent
PRICE_FILE = ROOT / "stock_trading_data_close.csv"
INFO_FILE = ROOT / "stock_info_data.csv"

prices = pd.read_csv(PRICE_FILE)
info = pd.read_csv(INFO_FILE)

required_prices = {"Date", "Ticker", "Close"}
required_info = {"Ticker", "Sector"}
if not required_prices.issubset(prices.columns):
    raise ValueError(f"Price file must contain columns: {sorted(required_prices)}")
if not required_info.issubset(info.columns):
    raise ValueError(f"Info file must contain columns: {sorted(required_info)}")

prices = prices[["Date", "Ticker", "Close"]].copy()
prices["Date"] = pd.to_datetime(prices["Date"], errors="coerce")
prices["Close"] = pd.to_numeric(prices["Close"], errors="coerce")
prices = prices.dropna(subset=["Date", "Ticker", "Close"])
info = info[["Ticker", "Sector"]].dropna().drop_duplicates()
if prices.empty or info.empty:
    raise ValueError("Input files must contain valid price and industry rows")
if info["Ticker"].duplicated().any():
    raise ValueError("Each ticker must map to exactly one sector")

prices = prices.sort_values(["Ticker", "Date"], kind="mergesort")
prices["ma_5"] = prices.groupby("Ticker", sort=False)["Close"].transform(
    lambda values: values.rolling(window=5, min_periods=5).mean()
)
prices["ma_20"] = prices.groupby("Ticker", sort=False)["Close"].transform(
    lambda values: values.rolling(window=20, min_periods=20).mean()
)
prices["ma_60"] = prices.groupby("Ticker", sort=False)["Close"].transform(
    lambda values: values.rolling(window=60, min_periods=60).mean()
)

analysis_date = prices["Date"].max()
latest = prices.loc[prices["Date"].eq(analysis_date)].merge(
    info, on="Ticker", how="inner", validate="many_to_one"
)
if latest.empty:
    raise ValueError("No latest-day price rows match tickers in the info file")
latest["is_strong"] = (
    latest["Close"].gt(latest["ma_60"])
    & latest["ma_5"].gt(latest["ma_20"])
).fillna(False)

industry_names = sorted(info["Sector"].astype(str).unique().tolist())
strong_counts = (
    latest.loc[latest["is_strong"]]
    .groupby("Sector")["Ticker"]
    .nunique()
    .reindex(industry_names, fill_value=0)
    .astype(int)
)
all_counts = (
    info.groupby("Sector")["Ticker"]
    .nunique()
    .reindex(industry_names, fill_value=0)
    .astype(int)
)

pd.DataFrame({"industry": strong_counts.index, "count": strong_counts.values}).to_csv(
    ROOT / "strong_stocks_by_industry_count.csv", index=False
)
pd.DataFrame(
    {"industry": all_counts.index, "total_count": all_counts.values}
).to_csv(ROOT / "all_stocks_by_industry_count.csv", index=False)

n_strong = int(latest["is_strong"].sum())
n_latest = int(latest["Ticker"].nunique())
nonstrong = latest.loc[~latest["is_strong"]]
results = {
    "analysis_date": str(analysis_date.date()),
    "strong_stock_count": n_strong,
    "strong_stock_share": float(n_strong / n_latest) if n_latest else 0.0,
    "non_strong_stock_count": int(n_latest - n_strong),
    "latest_stock_count": n_latest,
    "mean_close_latest": float(latest["Close"].mean()),
    "median_close_latest": float(latest["Close"].median()),
    "mean_ma5_latest": float(latest["ma_5"].mean()),
    "mean_ma20_latest": float(latest["ma_20"].mean()),
    "top_industry": str(all_counts.sort_values(ascending=False, kind="mergesort").index[0]),
    "top_industry_total_count": int(all_counts.max()),
    "industry_count": int(len(industry_names)),
    "all_classified_stock_count": int(info["Ticker"].nunique()),
    "non_strong_close_mean": float(nonstrong["Close"].mean()) if not nonstrong.empty else 0.0,
}
with (ROOT / "results.json").open("w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, allow_nan=False)
    f.write("\n")
