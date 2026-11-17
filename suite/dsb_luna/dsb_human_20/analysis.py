from pathlib import Path
import json
import pandas as pd


def main():
    base = Path(__file__).resolve().parent
    raw = pd.read_csv(base / "data.csv")

    # Carry each customer's most recent known ID forward in transaction row order.
    filled = raw.copy()
    filled["CustomerID"] = filled["CustomerID"].ffill()
    filled.to_csv(base / "step1_filled.csv", index=False)

    amount = filled["Amount"]
    lower = float(amount.quantile(0.01))
    upper = float(amount.quantile(0.99))
    cleaned = filled.loc[amount.between(lower, upper)].copy()
    cleaned.to_csv(base / "step2_no_outliers.csv", index=False)

    minimum = float(cleaned["Amount"].min())
    maximum = float(cleaned["Amount"].max())
    normalized = cleaned.copy()
    if maximum == minimum:
        normalized["Amount"] = 0.0
    else:
        normalized["Amount"] = (cleaned["Amount"] - minimum) / (maximum - minimum)
    normalized.to_csv(base / "step3_normalized.csv", index=False)

    dated = normalized.copy()
    dated["TransactionDate"] = pd.to_datetime(dated["TransactionDate"])
    dated.to_csv(base / "step4_datetime.csv", index=False, date_format="%Y-%m-%d %H:%M:%S.%f")

    final = pd.get_dummies(dated, columns=["Category"], dtype=int)
    final.to_csv(base / "final_output.csv", index=False)

    category_counts = cleaned["Category"].value_counts()
    top_category = str(category_counts.index[0])
    runner_up_count = int(category_counts.iloc[1]) if len(category_counts) > 1 else 0
    results = {
        "n_raw_transactions": int(len(raw)),
        "n_clean_transactions": int(len(cleaned)),
        "n_customer_ids_raw": int(raw["CustomerID"].notna().sum()),
        "n_customer_ids_filled": int(filled["CustomerID"].notna().sum()),
        "mean_amount_raw": float(raw["Amount"].mean()),
        "mean_amount_clean": float(cleaned["Amount"].mean()),
        "top_category": top_category,
        "top_category_count": int(category_counts.iloc[0]),
        "runner_up_category_count": runner_up_count,
        "n_categories": int(cleaned["Category"].nunique()),
        "amount_p01": lower,
        "amount_p99": upper,
        "amount_min_normalized_source": minimum,
        "amount_max_normalized_source": maximum,
        "normalized_amount_min": float(normalized["Amount"].min()),
        "normalized_amount_max": float(normalized["Amount"].max()),
    }
    with (base / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
