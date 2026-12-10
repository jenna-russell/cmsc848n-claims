"""Detect and replace local outliers in the closing-price time series."""
from pathlib import Path
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INPUT_FILE = Path("ultimate_data.csv")
OUTLIER_FILE = Path("outliers_detected.csv")
SMOOTHED_FILE = Path("smoothed_data.csv")
PLOT_FILE = Path("outlier_detection_plot.png")
RESULTS_FILE = Path("results.json")
WINDOW_SIZE = 21
OUTLIER_THRESHOLD = 3.5
NEARBY_REPLACEMENT_COUNT = 10


def nearest_other_positions(position: int, n_rows: int, count: int) -> np.ndarray:
    """Return up to `count` row positions nearest to position, excluding it."""
    candidates = np.arange(n_rows)
    candidates = candidates[candidates != position]
    order = np.argsort(np.abs(candidates - position), kind="stable")
    return candidates[order[:count]]


def detect_outliers(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use a local robust z score against up to 20 neighboring observations."""
    scores = np.zeros(len(values), dtype=float)
    flags = np.zeros(len(values), dtype=bool)
    neighbor_count = WINDOW_SIZE - 1
    for i, value in enumerate(values):
        positions = nearest_other_positions(i, len(values), neighbor_count)
        neighbors = values[positions]
        center = float(np.median(neighbors))
        mad = float(np.median(np.abs(neighbors - center)))
        robust_scale = 1.4826 * mad
        if robust_scale <= np.finfo(float).eps:
            robust_scale = float(np.std(neighbors, ddof=0))
        if robust_scale <= np.finfo(float).eps:
            scores[i] = 0.0 if np.isclose(value, center) else float("inf")
        else:
            scores[i] = abs(float(value) - center) / robust_scale
        flags[i] = scores[i] > OUTLIER_THRESHOLD
    return flags, scores


def replace_outliers(values: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """Replace each flagged value with the mean of its 10 nearest unflagged rows."""
    adjusted = values.astype(float, copy=True)
    valid_positions = np.flatnonzero(~flags)
    for i in np.flatnonzero(flags):
        candidates = valid_positions[valid_positions != i]
        if len(candidates) < NEARBY_REPLACEMENT_COUNT:
            candidates = np.flatnonzero(np.arange(len(values)) != i)
        order = np.argsort(np.abs(candidates - i), kind="stable")
        selected = candidates[order[:NEARBY_REPLACEMENT_COUNT]]
        adjusted[i] = float(np.mean(values[selected]))
    return adjusted


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Required input not found: {INPUT_FILE}")
    source = pd.read_csv(INPUT_FILE)
    required = {"Date", "closing price"}
    missing = required.difference(source.columns)
    if missing:
        raise ValueError(f"{INPUT_FILE} is missing required columns: {sorted(missing)}")

    dates = source["Date"].astype(str)
    values = pd.to_numeric(source["closing price"], errors="coerce").to_numpy(dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("closing price must contain at least one finite numeric value")

    flags, scores = detect_outliers(values)
    adjusted = replace_outliers(values, flags)
    row_index = np.arange(len(values), dtype=int)

    pd.DataFrame({
        "index": row_index,
        "value": values,
        "is_outlier": flags,
    }).to_csv(OUTLIER_FILE, index=False)

    pd.DataFrame({
        "index": row_index,
        "Date": dates,
        "original_closing_price": values,
        "adjusted_closing_price": adjusted,
    }).to_csv(SMOOTHED_FILE, index=False)

    # Local absolute residual uses the same 20-neighbor median as the detector.
    local_residual = np.empty(len(values), dtype=float)
    for i, value in enumerate(values):
        positions = nearest_other_positions(i, len(values), WINDOW_SIZE - 1)
        local_residual[i] = abs(float(value) - float(np.median(values[positions])))
    flagged_residual_mean = float(np.mean(local_residual[flags])) if flags.any() else 0.0
    unflagged_residual_mean = float(np.mean(local_residual[~flags])) if (~flags).any() else 0.0
    raw_daily_change = float(np.mean(np.abs(np.diff(values)))) if len(values) > 1 else 0.0
    smooth_daily_change = float(np.mean(np.abs(np.diff(adjusted)))) if len(values) > 1 else 0.0
    raw_std = float(np.std(values, ddof=0))
    smooth_std = float(np.std(adjusted, ddof=0))

    month_counts = pd.DataFrame({
        "month": pd.to_datetime(dates, errors="coerce").dt.strftime("%Y-%m"),
        "is_outlier": flags,
    }).dropna(subset=["month"])
    counts = month_counts.loc[month_counts["is_outlier"]].groupby("month").size()
    if len(counts):
        peak_month = str(counts.idxmax())
        peak_month_outlier_count = int(counts.max())
        n_months_at_peak_outlier_count = int((counts == counts.max()).sum())
    else:
        peak_month = "none"
        peak_month_outlier_count = 0
        n_months_at_peak_outlier_count = 0

    results = {
        "n_observations": int(len(values)),
        "n_outliers": int(flags.sum()),
        "outlier_share": float(flags.mean()),
        "mean_local_deviation_outliers": flagged_residual_mean,
        "mean_local_deviation_non_outliers": unflagged_residual_mean,
        "std_closing_price_original": raw_std,
        "std_closing_price_smoothed": smooth_std,
        "mean_abs_daily_change_original": raw_daily_change,
        "mean_abs_daily_change_smoothed": smooth_daily_change,
        "peak_outlier_month": peak_month,
        "peak_month_outlier_count": peak_month_outlier_count,
        "n_months_at_peak_outlier_count": n_months_at_peak_outlier_count,
        "max_robust_local_score": float(np.max(scores)),
    }
    RESULTS_FILE.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    x = pd.to_datetime(dates, errors="coerce")
    fig, ax = plt.subplots(figsize=(13, 6.5), constrained_layout=True)
    ax.plot(x, values, color="#52677A", linewidth=1.15, alpha=0.78, label="Original closing price")
    ax.plot(x, adjusted, color="#D18A24", linewidth=1.65, label="Smoothed closing price")
    if flags.any():
        ax.scatter(x[flags], values[flags], color="#B54442", edgecolor="white", linewidth=0.6,
                   s=45, zorder=4, label="Detected outlier")
        ax.scatter(x[flags], adjusted[flags], color="#D18A24", edgecolor="white", linewidth=0.6,
                   marker="D", s=30, zorder=5, label="Replacement value")
    ax.set_title("Sliding-window outlier detection and replacement", loc="left", fontsize=15, pad=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Closing price")
    ax.grid(axis="y", color="#DCE2E7", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    fig.savefig(PLOT_FILE, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
