"""Clean and preprocess the retail transactions in data.csv."""

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data.csv"


def plain_float(value):
    return float(value)


def main():
    df = pd.read_csv(INPUT)

    # 1. Remove rows without a customer identifier.
    without_missing_customer = df.dropna(subset=["CustomerID"]).copy()
    without_missing_customer.to_csv(ROOT / "cleaned_no_missing_customer.csv", index=False)

    # 2. Exclude values strictly outside each column's 1st-to-99th percentile range.
    bounds = {
        column: (
            without_missing_customer[column].quantile(0.01),
            without_missing_customer[column].quantile(0.99),
        )
        for column in ("Quantity", "UnitPrice")
    }
    outlier_masks = {
        column: (without_missing_customer[column] < lower)
        | (without_missing_customer[column] > upper)
        for column, (lower, upper) in bounds.items()
    }
    any_outlier = outlier_masks["Quantity"] | outlier_masks["UnitPrice"]
    cleaned = without_missing_customer.loc[~any_outlier].copy()
    cleaned.to_csv(ROOT / "cleaned_no_outliers.csv", index=False)

    # 3. Min-Max scale the two numeric columns (constant columns map to zero).
    normalized = cleaned.copy()
    for column in ("Quantity", "UnitPrice"):
        minimum = cleaned[column].min()
        maximum = cleaned[column].max()
        if pd.isna(minimum) or pd.isna(maximum):
            normalized[column] = cleaned[column].astype(float)
        elif maximum == minimum:
            normalized[column] = 0.0
        else:
            normalized[column] = (cleaned[column] - minimum) / (maximum - minimum)
    normalized.to_csv(ROOT / "normalized_data.csv", index=False)

    # 4. Parse InvoiceDate as datetime before serializing the output.
    with_datetime = normalized.copy()
    with_datetime["InvoiceDate"] = pd.to_datetime(with_datetime["InvoiceDate"])
    with_datetime.to_csv(ROOT / "data_with_datetime.csv", index=False)

    # 5. One-hot encode Country and write the final result.
    final = pd.get_dummies(with_datetime, columns=["Country"], dtype=int)
    final.to_csv(ROOT / "final_cleaned_data.csv", index=False)

    # Country comparisons describe the customer-ID-complete population before
    # percentile trimming; this preserves each represented country for comparison.
    country_metrics = without_missing_customer.groupby("Country", dropna=False).agg(
        mean_quantity=("Quantity", "mean"),
        mean_unit_price=("UnitPrice", "mean"),
        row_count=("InvoiceNo", "size"),
    )
    top_quantity_country = str(country_metrics["mean_quantity"].idxmax())

    results = {
        "input_rows": int(len(df)),
        "rows_after_customer_id_removal": int(len(without_missing_customer)),
        "rows_after_outlier_removal": int(len(cleaned)),
        "rows_removed_for_missing_customer_id": int(len(df) - len(without_missing_customer)),
        "rows_removed_as_outliers": int(any_outlier.sum()),
        "quantity_outlier_rows": int(outlier_masks["Quantity"].sum()),
        "unit_price_outlier_rows": int(outlier_masks["UnitPrice"].sum()),
        "quantity_lower_bound": plain_float(bounds["Quantity"][0]),
        "quantity_upper_bound": plain_float(bounds["Quantity"][1]),
        "unit_price_lower_bound": plain_float(bounds["UnitPrice"][0]),
        "unit_price_upper_bound": plain_float(bounds["UnitPrice"][1]),
        "mean_quantity_us": plain_float(country_metrics.loc["US", "mean_quantity"]),
        "mean_quantity_uk": plain_float(country_metrics.loc["UK", "mean_quantity"]),
        "mean_quantity_fr": plain_float(country_metrics.loc["FR", "mean_quantity"]),
        "mean_unit_price_us": plain_float(country_metrics.loc["US", "mean_unit_price"]),
        "mean_unit_price_uk": plain_float(country_metrics.loc["UK", "mean_unit_price"]),
        "mean_unit_price_fr": plain_float(country_metrics.loc["FR", "mean_unit_price"]),
        "mean_quantity_top_country": top_quantity_country,
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
