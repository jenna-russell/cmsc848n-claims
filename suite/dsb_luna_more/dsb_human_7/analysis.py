#!/usr/bin/env python3
"""Reproducible analysis of the UCI Online Retail II workbook."""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ttest_ind


SEED = 0
INPUT = Path("online_retail_II.xlsx")
random.seed(SEED)
np.random.seed(SEED)
sns.set_theme(style="whitegrid", context="notebook")


def apriori_vertical(baskets, min_support=0.01, max_len=3):
    """Apriori with vertical transaction-id sets; returns frequent sets and supports."""
    n = len(baskets)
    item_tids = {}
    for tid, basket in enumerate(baskets):
        for item in basket:
            item_tids.setdefault(item, set()).add(tid)
    threshold = max(1, math.ceil(min_support * n))
    frequent = {}
    level = {frozenset([item]): tids for item, tids in item_tids.items() if len(tids) >= threshold}
    for k in range(1, max_len + 1):
        if not level:
            break
        for items, tids in level.items():
            frequent[items] = len(tids) / n
        if k == max_len:
            break
        prev = sorted(level, key=lambda s: tuple(sorted(s)))
        prev_set = set(prev)
        candidates = set()
        for i, left in enumerate(prev):
            for right in prev[i + 1:]:
                merged = left | right
                if len(merged) != k + 1:
                    continue
                if all(frozenset(sub) in prev_set for sub in itertools.combinations(merged, k)):
                    candidates.add(merged)
        next_level = {}
        for candidate in candidates:
            parts = [level[frozenset(part)] for part in itertools.combinations(candidate, k)]
            tids = set.intersection(*parts)
            if len(tids) >= threshold:
                next_level[candidate] = tids
        level = next_level
    return frequent


def money(x):
    return float(x) if pd.notna(x) else 0.0


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Required input not found: {INPUT}")
    xls = pd.ExcelFile(INPUT)
    frames = [pd.read_excel(INPUT, sheet_name=s, engine="openpyxl") for s in xls.sheet_names]
    df = pd.concat(frames, ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    required = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["LineValue"] = df["Quantity"] * df["Price"]
    df["InvoiceText"] = df["Invoice"].astype(str).str.strip()
    df["IsPurchase"] = (df["Quantity"] > 0) & (df["Price"] > 0) & ~df["InvoiceText"].str.startswith("C", na=False)
    sales = df[df["IsPurchase"] & df["InvoiceDate"].notna() & df["StockCode"].notna() & df["Description"].notna()].copy()
    sales["Country"] = sales["Country"].fillna("Unknown").astype(str)
    sales["StockCode"] = sales["StockCode"].astype(str)
    sales["Description"] = sales["Description"].astype(str).str.strip()
    sales["InvoiceKey"] = sales["InvoiceText"]

    # Country chart: number of distinct completed purchase invoices.
    country = sales.groupby("Country")["InvoiceKey"].nunique().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(13, 8))
    country.sort_values().plot.barh(ax=ax, color="#3977a8")
    ax.set(title="Completed purchase transactions by country", xlabel="Distinct purchase invoices", ylabel="Country")
    fig.tight_layout(); fig.savefig("distribution_by_country.png", dpi=180); plt.close(fig)

    # Net sales include returns/cancellations (negative quantities); invalid dates/prices are omitted.
    trend = df[df["InvoiceDate"].notna() & df["Price"].notna() & df["Quantity"].notna()].copy()
    trend = trend[~trend["InvoiceText"].str.startswith("C", na=False)]
    monthly = trend.set_index("InvoiceDate")["LineValue"].resample("MS").sum()
    fig, ax = plt.subplots(figsize=(13, 5.8))
    ax.plot(monthly.index, monthly.values, color="#176b57", linewidth=1.8, marker="o", markersize=3)
    ax.set(title="Monthly net sales over time", xlabel="Invoice month", ylabel="Net sales (quantity × unit price)")
    ax.ticklabel_format(axis="y", style="plain")
    fig.tight_layout(); fig.savefig("sales_trends_over_time.png", dpi=180); plt.close(fig)

    # Correlation uses behavioral numeric fields, excluding customer/invoice identifiers.
    corr_data = sales.assign(
        InvoiceHour=sales["InvoiceDate"].dt.hour,
        Weekday=sales["InvoiceDate"].dt.dayofweek,
        Month=sales["InvoiceDate"].dt.month,
    )[["Quantity", "Price", "LineValue", "InvoiceHour", "Weekday", "Month"]]
    corr = corr_data.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True, ax=ax, cbar_kws={"shrink": .8})
    ax.set_title("Correlation between transaction and time features")
    fig.tight_layout(); fig.savefig("correlation_heatmap.png", dpi=180); plt.close(fig)

    # Product popularity table: volume, sales value, order reach and customer reach.
    by_product = sales.groupby(["StockCode", "Description"], dropna=False).agg(
        units_sold=("Quantity", "sum"), gross_sales=("LineValue", "sum"),
        invoice_count=("InvoiceKey", "nunique"), customer_count=("Customer ID", "nunique"),
    ).reset_index()
    by_product = by_product.sort_values(["units_sold", "gross_sales"], ascending=False)
    by_product.insert(0, "rank_by_units", np.arange(1, len(by_product) + 1))
    by_product.to_csv("popular_products_analysis.csv", index=False)

    # Basket analysis across all completed purchases; missing customer IDs remain valid baskets.
    baskets_frame = sales.groupby("InvoiceKey")["StockCode"].agg(lambda x: frozenset(x))
    baskets = [set(x) for x in baskets_frame if x]
    itemsets = apriori_vertical(baskets, min_support=0.01, max_len=3)
    item_desc = sales.drop_duplicates("StockCode").set_index("StockCode")["Description"].to_dict()
    item_rows = []
    for itemset, support in itemsets.items():
        codes = sorted(itemset)
        item_rows.append({"record_type": "itemset", "items": " | ".join(codes),
                          "descriptions": " | ".join(item_desc.get(c, "") for c in codes),
                          "support": support, "confidence": np.nan, "lift": np.nan,
                          "antecedent": "", "consequent": ""})
    for itemset, support in itemsets.items():
        if len(itemset) < 2:
            continue
        for nleft in range(1, len(itemset)):
            for left_tuple in itertools.combinations(sorted(itemset), nleft):
                left = frozenset(left_tuple); right = itemset - left
                left_support = itemsets.get(left)
                right_support = itemsets.get(right)
                if not left_support or not right_support:
                    continue
                confidence = support / left_support
                item_rows.append({"record_type": "rule", "items": "", "descriptions": "",
                                  "support": support, "confidence": confidence,
                                  "lift": confidence / right_support,
                                  "antecedent": " | ".join(sorted(left)),
                                  "consequent": " | ".join(sorted(right))})
    baskets_csv = pd.DataFrame(item_rows, columns=["record_type", "items", "descriptions", "support", "confidence", "lift", "antecedent", "consequent"])
    baskets_csv.sort_values(["record_type", "support", "confidence"], ascending=[True, False, False], na_position="last").to_csv("frequent_itemsets.csv", index=False)

    # Customer purchasing pattern summary from invoice-level baskets.
    invoice_customer = sales.groupby("InvoiceKey").agg(customer=("Customer ID", "first"),
                                                       country=("Country", "first"),
                                                       n_items=("StockCode", "nunique"),
                                                       revenue=("LineValue", "sum"))
    identified = invoice_customer[invoice_customer["customer"].notna()]
    orders_per_customer = identified.groupby("customer").size()
    repeat_ids = orders_per_customer[orders_per_customer >= 2].index
    repeat_orders = identified[identified["customer"].isin(repeat_ids)]
    one_time_orders = identified[~identified["customer"].isin(repeat_ids)]
    uk_orders = invoice_customer[invoice_customer["country"].str.casefold().eq("united kingdom")]
    other_orders = invoice_customer[~invoice_customer["country"].str.casefold().eq("united kingdom")]
    t_stat, p_value = ttest_ind(uk_orders["n_items"], other_orders["n_items"], equal_var=False, nan_policy="omit")

    # Matching twelve-month comparison windows across the two retail periods.
    monthly_sales = trend.set_index("InvoiceDate")["LineValue"].resample("MS").sum()
    p1 = float(monthly_sales.loc["2009-12-01":"2010-11-01"].sum())
    p2 = float(monthly_sales.loc["2010-12-01":"2011-11-01"].sum())
    uk_count = int(uk_orders.index.nunique())
    non_uk_count = int(other_orders.index.nunique())
    top_country = str(country.index[0])
    top_product = by_product.iloc[0]
    largest_month = monthly_sales.idxmax()
    smallest_month = monthly_sales.idxmin()
    top_correlation = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().abs().idxmax()
    correlation_value = float(corr.loc[top_correlation[0], top_correlation[1]])
    rules_df = baskets_csv[baskets_csv["record_type"] == "rule"].copy()
    best_rule = rules_df.sort_values(["lift", "confidence", "support"], ascending=False).head(1)
    if len(best_rule):
        best = best_rule.iloc[0]
        best_rule_text = f"{best['antecedent']} → {best['consequent']}"
        best_rule_lift = float(best["lift"])
        best_rule_conf = float(best["confidence"])
    else:
        best_rule_text, best_rule_lift, best_rule_conf = "No qualifying rules", 0.0, 0.0

    results = {
        "n_input_rows": int(len(df)), "n_purchase_invoices": int(sales["InvoiceKey"].nunique()),
        "n_countries": int(sales["Country"].nunique()), "top_country": top_country,
        "top_country_invoice_count": int(country.iloc[0]), "uk_invoice_count": uk_count,
        "non_uk_invoice_count": non_uk_count,
        "sales_period_2009_12_to_2010_11": money(p1), "sales_period_2010_12_to_2011_11": money(p2),
        "n_months": int(len(monthly_sales)), "largest_sales_month": str(largest_month.strftime("%Y-%m")),
        "largest_month_net_sales": money(monthly_sales.loc[largest_month]),
        "smallest_sales_month": str(smallest_month.strftime("%Y-%m")),
        "smallest_month_net_sales": money(monthly_sales.loc[smallest_month]),
        "strongest_corr_feature_1": str(top_correlation[0]), "strongest_corr_feature_2": str(top_correlation[1]),
        "strongest_corr_value": correlation_value,
        "top_product_description": str(top_product["Description"]), "top_product_units": int(top_product["units_sold"]),
        "top_product_invoice_count": int(top_product["invoice_count"]),
        "n_frequent_itemsets": int(sum(1 for x in item_rows if x["record_type"] == "itemset")),
        "n_association_rules": int(len(rules_df)), "min_support": 0.01,
        "max_itemset_len": 3, "best_rule": best_rule_text,
        "best_rule_lift": best_rule_lift, "best_rule_confidence": best_rule_conf,
        "uk_mean_distinct_products_per_invoice": float(uk_orders["n_items"].mean()),
        "non_uk_mean_distinct_products_per_invoice": float(other_orders["n_items"].mean()),
        "uk_vs_non_uk_basket_size_p": float(p_value),
        "repeat_customer_order_count": int(len(repeat_orders)), "one_time_customer_order_count": int(len(one_time_orders)),
        "repeat_customer_mean_order_sales": money(repeat_orders["revenue"].mean()),
        "one_time_customer_mean_order_sales": money(one_time_orders["revenue"].mean()),
        "repeat_customer_count": int(len(repeat_ids)), "identified_customer_count": int(len(orders_per_customer)),
    }
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)

    # PDF report includes all three exported charts and concise, computed findings.
    with PdfPages("comprehensive_report.pdf") as pdf:
        fig = plt.figure(figsize=(8.27, 11.69)); fig.clf()
        fig.text(.08, .94, "Online Retail II: Data Analysis", fontsize=24, weight="bold", va="top")
        fig.text(.08, .895, "UCI Machine Learning Repository workbook", fontsize=12, color="#555555")
        summary = [
            f"The workbook contains {len(df):,} rows and {len(xls.sheet_names)} annual sheets, spanning {monthly_sales.index.min():%b %Y} to {monthly_sales.index.max():%b %Y}.",
            f"Completed positive-quantity purchases include {results['n_purchase_invoices']:,} distinct invoices across {results['n_countries']} countries; {top_country} has the most ({country.iloc[0]:,}).",
            f"Monthly net sales include negative line values as returns and total {p1:,.2f} in Dec 2009–Nov 2010 and {p2:,.2f} in Dec 2010–Nov 2011.",
            f"The most purchased product by units is {top_product['Description']} ({int(top_product['units_sold']):,} units across {int(top_product['invoice_count']):,} invoices).",
            f"Apriori at 1% invoice support found {results['n_frequent_itemsets']:,} frequent itemsets (up to three products) and {len(rules_df):,} directional association rules.",
            f"The highest-lift rule is {best_rule_text} (lift {best_rule_lift:.2f}; confidence {best_rule_conf:.1%}). Rules describe co-purchase association, not causal influence.",
            f"Identified repeat customers: {len(repeat_ids):,} of {len(orders_per_customer):,}; mean invoice sales are {repeat_orders['revenue'].mean():,.2f} for repeat-customer orders and {one_time_orders['revenue'].mean():,.2f} for one-time-customer orders.",
            f"UK invoices average {uk_orders['n_items'].mean():.2f} distinct products versus {other_orders['n_items'].mean():.2f} outside the UK (Welch t-test p={p_value:.3g}; invoice-level descriptive comparison).",
        ]
        y = .84
        for s in summary:
            fig.text(.09, y, "• " + s, fontsize=10.4, va="top", wrap=True)
            y -= .084 if len(s) < 145 else .105
        fig.text(.08, .095, "Definitions: completed purchases require Quantity > 0 and Price > 0 and exclude cancellation invoice IDs. Country counts are distinct purchase invoices. Monthly net sales sum Quantity × Price, retaining negative quantities and excluding cancellation invoice IDs. Product ranks use units sold. Baskets contain unique stock codes per completed invoice; customer IDs are not required for basket inclusion.", fontsize=8.7, va="top", wrap=True)
        pdf.savefig(fig); plt.close(fig)

        for path, title, caption in [
            ("distribution_by_country.png", "Transactions by country", "Count of distinct invoices containing completed positive-quantity purchases."),
            ("sales_trends_over_time.png", "Net sales over time", "Monthly sum of quantity × unit price; negative quantities reduce net sales."),
            ("correlation_heatmap.png", "Feature correlation", "Pearson correlations between line quantity/value, unit price, and invoice time fields; customer identifiers are excluded."),
        ]:
            fig = plt.figure(figsize=(8.27, 11.69)); fig.clf()
            fig.text(.08, .95, title, fontsize=20, weight="bold", va="top")
            img = plt.imread(path)
            ax = fig.add_axes([.07, .31, .86, .53]); ax.imshow(img); ax.axis("off")
            fig.text(.08, .23, caption, fontsize=11, va="top", wrap=True)
            pdf.savefig(fig); plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69)); fig.clf()
        fig.text(.08, .95, "Mining results and business implications", fontsize=19, weight="bold", va="top")
        notes = [
            "Product popularity combines unit volume, gross sales value, invoice reach, and identified-customer reach. High unit volume can support replenishment planning; revenue and customer reach provide complementary views of commercial importance.",
            f"Basket mining used {len(baskets):,} purchase invoices, a minimum support of 1%, and a maximum itemset length of three. An association rule's confidence estimates the share of antecedent baskets also containing its consequent; lift compares that share with the consequent's baseline support.",
            f"Top lift rule: {best_rule_text}; confidence {best_rule_conf:.1%}, lift {best_rule_lift:.2f}. A high lift can help prioritize cross-sell tests, but support and confidence should also be reviewed before merchandising changes.",
            f"Repeat identified customers account for {len(repeat_orders):,} invoices versus {len(one_time_orders):,} one-time-customer invoices. Differences in average invoice value can inform retention experiments, while customer IDs absent from the source cannot be assigned to customer cohorts.",
            f"The country distribution is concentrated in {top_country}. Country-specific inventory and campaign decisions should consider the transaction mix and the fact that invoice counts do not measure revenue.",
            f"The strongest absolute feature correlation is {top_correlation[0]} with {top_correlation[1]} (r={correlation_value:.2f}). Quantity and line value are mathematically coupled through line value = quantity × unit price, so this association should not be interpreted as an independent business driver.",
        ]
        y = .86
        for s in notes:
            fig.text(.09, y, "• " + s, fontsize=11, va="top", wrap=True); y -= .115
        fig.text(.08, .15, "Method note: Apriori enumerates frequent sets through vertical transaction-ID intersections. Itemsets and rules are both recorded in frequent_itemsets.csv. Support is the fraction of all completed-purchase invoices containing the set; rule confidence and lift are shown for directional rules.", fontsize=9, va="top", wrap=True)
        pdf.savefig(fig); plt.close(fig)


if __name__ == "__main__":
    main()
