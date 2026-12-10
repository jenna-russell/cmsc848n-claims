"""Prepare the 2000 Census PUMS sample and summarize income inequality."""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

BASE = Path(__file__).resolve().parent
INPUT = BASE / "data_pums_2000.csv"
CLEANED = BASE / "cleaned_data.csv"
FIGURE = BASE / "lorenz_curve.png"
GINI_TEXT = BASE / "gini_coefficient.txt"
RESULTS = BASE / "results.json"


def main():
    raw = pd.read_csv(INPUT)
    required = {"AGE", "INCTOT"}
    missing_columns = required.difference(raw.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    # Coerce malformed values to missing and retain plausible age and nonnegative income.
    data = raw[["AGE", "INCTOT"]].copy()
    data["AGE"] = pd.to_numeric(data["AGE"], errors="coerce")
    data["INCTOT"] = pd.to_numeric(data["INCTOT"], errors="coerce")
    valid = (
        np.isfinite(data["AGE"])
        & np.isfinite(data["INCTOT"])
        & data["AGE"].between(15, 120)
        & (data["INCTOT"] >= 0)
    )
    data = data.loc[valid].copy()
    if data.empty:
        raise ValueError("No valid records remain after cleaning.")

    data["AGE"] = data["AGE"].astype(int)
    data["INCTOT"] = data["INCTOT"].astype(float)
    age_bins = [14, 24, 54, 120]
    age_labels = ["younger adults", "prime-age adults", "older adults"]
    data["age_group"] = pd.cut(data["AGE"], bins=age_bins, labels=age_labels).astype("string")
    data.to_csv(CLEANED, index=False)

    incomes = data["INCTOT"].to_numpy(dtype=float)
    sorted_income = np.sort(incomes)
    total_income = float(sorted_income.sum())
    if total_income > 0:
        cumulative_income_share = np.concatenate(([0.0], np.cumsum(sorted_income) / total_income))
        population_share = np.linspace(0.0, 1.0, len(sorted_income) + 1)
        gini = float(1.0 - 2.0 * np.trapezoid(cumulative_income_share, population_share))
    else:
        cumulative_income_share = np.zeros(len(sorted_income) + 1)
        population_share = np.linspace(0.0, 1.0, len(sorted_income) + 1)
        gini = 0.0

    plt.figure(figsize=(7, 6))
    plt.plot(population_share, cumulative_income_share, color="#2457A7", linewidth=2,
             label=f"Lorenz curve (Gini = {gini:.3f})")
    plt.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=1,
             label="Equality line")
    plt.xlabel("Cumulative share of people, ordered by income")
    plt.ylabel("Cumulative share of total income")
    plt.title("Lorenz Curve of Individual Total Income")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.2)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(FIGURE, dpi=160)
    plt.close()
    GINI_TEXT.write_text(f"{gini:.10f}\n", encoding="utf-8")

    by_age = data.groupby("age_group", observed=False)["INCTOT"]
    means = by_age.mean()
    counts = by_age.size()
    # Welch's two-sided t-tests compare mean total income between age bands.
    pairs = [("prime-age adults", "younger adults", "prime_vs_young"),
             ("older adults", "prime-age adults", "older_vs_prime"),
             ("older adults", "younger adults", "older_vs_young")]
    p_values = {}
    for first, second, key in pairs:
        a = data.loc[data["age_group"] == first, "INCTOT"].to_numpy(dtype=float)
        b = data.loc[data["age_group"] == second, "INCTOT"].to_numpy(dtype=float)
        p_values[key] = float(ttest_ind(a, b, equal_var=False).pvalue) if len(a) > 1 and len(b) > 1 else 1.0

    top_group = str(means.idxmax())
    top_decile_n = max(1, int(np.ceil(len(sorted_income) * 0.10)))
    top_decile_share = float(sorted_income[-top_decile_n:].sum() / total_income) if total_income > 0 else 0.0
    results = {
        "n_records": int(len(data)),
        "mean_income": float(data["INCTOT"].mean()),
        "median_income": float(data["INCTOT"].median()),
        "gini_coefficient": float(gini),
        "mean_income_15_24": float(means["younger adults"]),
        "mean_income_25_54": float(means["prime-age adults"]),
        "mean_income_55_plus": float(means["older adults"]),
        "n_age_15_24": int(counts["younger adults"]),
        "n_age_25_54": int(counts["prime-age adults"]),
        "n_age_55_plus": int(counts["older adults"]),
        "p_income_25_54_vs_15_24": p_values["prime_vs_young"],
        "p_income_55_plus_vs_25_54": p_values["older_vs_prime"],
        "p_income_55_plus_vs_15_24": p_values["older_vs_young"],
        "top_mean_income_age_group": top_group,
        "top_decile_income_share": float(top_decile_share),
    }
    RESULTS.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
