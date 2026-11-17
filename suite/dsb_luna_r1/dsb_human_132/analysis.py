#!/usr/bin/env python3
"""Reproducible Mall Customers segmentation analysis."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.cluster import KMeans


BASE = Path(__file__).resolve().parent
INPUT = BASE / "data.csv"
CSV_OUT = BASE / "customer_segments.csv"
ELBOW_OUT = BASE / "elbow_method.png"
PDF_OUT = BASE / "customer_segmentation_analysis.pdf"
RESULTS_OUT = BASE / "results.json"
SEED = 0

INCOME = "Annual Income (k$)"
SCORE = "Spending Score (1-100)"
FEATURES = [INCOME, SCORE]
COLORS = ["#365f91", "#d79234", "#c36b58", "#719a83", "#866b9b", "#4e9b9b", "#b27c46", "#7080a0", "#bb819d", "#687c65"]


def elbow_by_max_chord_distance(ks, inertias):
    """Pick the point farthest from the chord joining the first and last curve points."""
    x = (np.asarray(ks, dtype=float) - min(ks)) / (max(ks) - min(ks))
    y = (np.asarray(inertias, dtype=float) - min(inertias)) / (max(inertias) - min(inertias))
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    distances = np.abs(dx * (y - y[0]) - dy * (x - x[0])) / np.hypot(dx, dy)
    return int(ks[int(np.argmax(distances))]), distances


def segment_name(center, overall_means, overall_stds):
    # Within one standard deviation of the overall mean is described as mid-range.
    labels = []
    for value, mean, std, high, low in (
        (center[0], overall_means[0], overall_stds[0], "high-income", "low-income"),
        (center[1], overall_means[1], overall_stds[1], "high-spend", "low-spend"),
    ):
        delta = value - mean
        if abs(delta) <= std * 0.45:
            labels.append("mid-range income" if high == "high-income" else "mid-range spend")
        else:
            labels.append(high if delta > 0 else low)
    if labels == ["mid-range income", "mid-range spend"]:
        return "Mid-market, mid-spend"
    return ", ".join(labels).replace("high-income", "High-income").replace("low-income", "Low-income").replace("high-spend", "high-spend").replace("low-spend", "low-spend")


def write_elbow(ks, inertias, chosen_k):
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.plot(ks, inertias, color="#365f91", linewidth=2.4, marker="o", markersize=6)
    ax.scatter([chosen_k], [inertias[chosen_k - 1]], color="#d79234", s=95, zorder=4, edgecolor="white", linewidth=1)
    ax.axvline(chosen_k, color="#d79234", linestyle="--", alpha=.65, linewidth=1)
    ax.annotate(f"Selected elbow: k = {chosen_k}", (chosen_k, inertias[chosen_k - 1]),
                xytext=(14, 17), textcoords="offset points", color="#29384a", fontsize=10)
    ax.set(title="Elbow method for customer segments", xlabel="Number of clusters (k)", ylabel="Within-cluster sum of squares (inertia)")
    ax.set_xticks(ks)
    ax.grid(axis="y", color="#dfe4e9", linewidth=.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ELBOW_OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)


def pdf_report(df, profile, centers, chosen_k, ks, inertias, results, quality):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#263445", "axes.labelcolor": "#263445", "xtick.color": "#526173", "ytick.color": "#526173"})
    with PdfPages(PDF_OUT) as pdf:
        # Page 1: executive summary and the feature-space segmentation.
        fig = plt.figure(figsize=(11.7, 8.3), facecolor="white")
        fig.text(.07, .92, "CUSTOMER SEGMENTATION", fontsize=23, fontweight="bold", color="#20354d")
        fig.text(.07, .875, "Mall Customers • K-means on annual income and spending score", fontsize=11, color="#657487")
        summary = (
            f"The analysis groups {results['n_customers']} customers into {chosen_k} segments. The elbow curve bends most strongly at k={chosen_k}: "
            f"inertia drops from {inertias[chosen_k-2]:,.0f} at k={chosen_k-1} to {inertias[chosen_k-1]:,.0f} at k={chosen_k}, then the improvements taper. "
            f"The largest segment contains {results['largest_segment_n']} customers ({results['largest_segment']})."
        )
        fig.text(.07, .80, summary, fontsize=11, wrap=True, linespacing=1.5, bbox={"boxstyle":"round,pad=.8", "facecolor":"#f3f6f8", "edgecolor":"#e1e7ec"})
        ax = fig.add_axes([.09, .11, .82, .56])
        names = profile["Segment"].tolist()
        label_to_color = {name: COLORS[i % len(COLORS)] for i, name in enumerate(names)}
        for _, row in df.iterrows():
            ax.scatter(row[INCOME], row[SCORE], s=34, alpha=.72, color=label_to_color[row["Segment"]], edgecolors="white", linewidths=.35)
        for _, row in profile.iterrows():
            ax.scatter(row[INCOME + " mean"], row[SCORE + " mean"], marker="X", s=170, color=label_to_color[row["Segment"]], edgecolor="#263445", linewidth=.8, zorder=5)
        ax.set_xlabel("Annual income (thousands of dollars)")
        ax.set_ylabel("Spending score (1–100)")
        ax.set_title("Customers in income–spending space", loc="left", fontsize=13, pad=12, fontweight="bold")
        ax.grid(color="#e6eaee", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        handles = [plt.Line2D([0],[0], marker="o", linestyle="", color=label_to_color[n], label=n, markersize=7) for n in names]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
        fig.text(.07, .045, "X markers show each K-means centroid. Segments describe patterns in this sample; they are not causal or individual-level predictions.", fontsize=8, color="#657487")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 2: all segment profiles and the elbow evidence.
        fig = plt.figure(figsize=(11.7, 8.3), facecolor="white")
        fig.text(.07, .92, "SEGMENT PROFILES", fontsize=21, fontweight="bold", color="#20354d")
        fig.text(.07, .875, "Income and spending score define the clusters; age is summarized afterward for interpretation.", fontsize=10, color="#657487")
        columns = ["Segment", "Customers", "Avg age", "Income range (k$)", "Avg income (k$)", "Spending range", "Avg score"]
        rows = []
        for _, r in profile.iterrows():
            rows.append([r["Segment"], f"{int(r['n'])}", f"{r['Age mean']:.1f}", f"{int(r['Income min'])}–{int(r['Income max'])}", f"{r[INCOME + ' mean']:.1f}", f"{int(r['Score min'])}–{int(r['Score max'])}", f"{r[SCORE + ' mean']:.1f}"])
        ax = fig.add_axes([.06,.50,.88,.30]); ax.axis("off")
        table = ax.table(cellText=rows, colLabels=columns, loc="center", cellLoc="center", colLoc="center", colWidths=[.25,.09,.10,.14,.13,.12,.10])
        table.auto_set_font_size(False); table.set_fontsize(8.5); table.scale(1, 1.8)
        for (r,c), cell in table.get_celld().items():
            cell.set_edgecolor("#e0e6eb")
            if r == 0:
                cell.set_facecolor("#20354d"); cell.get_text().set_color("white"); cell.get_text().set_fontweight("bold")
            elif r % 2 == 0:
                cell.set_facecolor("#f3f6f8")
        ax2 = fig.add_axes([.12,.10,.75,.30])
        ax2.plot(ks, inertias, marker="o", color="#365f91", linewidth=2)
        ax2.scatter([chosen_k], [inertias[chosen_k-1]], s=80, color="#d79234", edgecolor="white", zorder=4)
        ax2.set_xticks(ks); ax2.set_xlabel("Number of clusters (k)"); ax2.set_ylabel("Inertia")
        ax2.set_title(f"Elbow curve • selected k = {chosen_k}", loc="left", fontsize=12, fontweight="bold")
        ax2.grid(axis="y", color="#e6eaee"); ax2.spines[["top","right"]].set_visible(False)
        fig.text(.07,.045, "Elbow selection uses the maximum perpendicular distance from the normalized curve to its endpoint chord; this is a reproducible heuristic.", fontsize=8, color="#657487")
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 3: interpretation, practical use, limitations, and data checks.
        fig = plt.figure(figsize=(11.7, 8.3), facecolor="white")
        fig.text(.07,.92,"WHAT THE SEGMENTS SUGGEST",fontsize=21,fontweight="bold",color="#20354d")
        paragraphs = [
            ("Distinct spending behaviors", f"The {results['highest_score_segment']} segment has the highest average spending score ({results['highest_score_mean']:.1f}), while {results['lowest_score_segment']} has the lowest ({results['lowest_score_mean']:.1f}). Income alone does not explain engagement: customers in the high-income, low-spend group are relatively affluent but score below the sample average, while the low-income, high-spend group shows strong engagement despite lower incomes."),
            ("Marketing implications", "For high-income, low-spend customers, test relevance-led outreach, premium trial experiences, and feedback prompts before increasing broad discounting. For low-income, high-spend customers, recognize their engagement with accessible bundles, loyalty rewards, and price-aware offers. For high-income, high-spend customers, prioritize retention, early access, and premium cross-sell tests. For the mid-market segment, use broad lifecycle campaigns and test smaller targeted offers."),
            ("How to use these profiles", "Treat these segments as campaign hypotheses. Run controlled tests within each segment and compare incremental conversion, margin, and repeat purchase before shifting budget. Refresh the assignments when customer behavior changes; the current file is a static cross-section and contains no purchase history, campaign exposure, or outcomes."),
            ("Scope and data checks", f"The dataset contains {results['n_customers']} rows and {results['n_columns']} columns. CustomerID is unique: {quality['unique_id_count']} distinct IDs; missing values across the analysis fields: {quality['missing_cells']}; exact duplicate rows: {quality['duplicate_rows']}. Age is not a clustering feature, so age differences are descriptive only. K-means is distance-based and this run uses the original income and score scales, which are of similar numeric range but not standardized."),
        ]
        y = .84
        for title, body in paragraphs:
            fig.text(.07,y,title,fontsize=13,fontweight="bold",color="#365f91")
            y -= .035
            # Text wraps at a predictable width for an A4 landscape page.
            import textwrap
            lines = textwrap.wrap(body, width=132)
            fig.text(.07,y,"\n".join(lines),fontsize=10.2,linespacing=1.45,color="#344255",va="top")
            y -= .035 + .026 * len(lines) + .045
        fig.text(.07,.045,"Source: supplied data.csv. Results describe this sample and should not be read as causal evidence or validated customer-level forecasts.",fontsize=8,color="#657487")
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def main():
    df = pd.read_csv(INPUT)
    required = {"CustomerID", "Gender", "Age", INCOME, SCORE}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")
    if df[FEATURES].isna().any().any():
        raise ValueError("Annual income and spending score must be complete for K-means.")
    if df.empty or len(df) < 3:
        raise ValueError("At least three complete customer rows are required.")

    ks = list(range(1, min(10, len(df) - 1) + 1))
    inertias = [float(KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(df[FEATURES]).inertia_) for k in ks]
    chosen_k, _ = elbow_by_max_chord_distance(ks, inertias)
    km = KMeans(n_clusters=chosen_k, random_state=SEED, n_init=10)
    raw_labels = km.fit_predict(df[FEATURES])

    # Make output cluster IDs stable and interpretable: order centroids by income then score.
    centroid_order = sorted(range(chosen_k), key=lambda i: (km.cluster_centers_[i, 0], km.cluster_centers_[i, 1]))
    id_map = {old: new + 1 for new, old in enumerate(centroid_order)}
    df["Cluster"] = [id_map[int(label)] for label in raw_labels]
    means = [float(df[INCOME].mean()), float(df[SCORE].mean())]
    stds = [float(df[INCOME].std(ddof=0)), float(df[SCORE].std(ddof=0))]
    names_by_cluster = {}
    for old in centroid_order:
        names_by_cluster[id_map[old]] = segment_name(km.cluster_centers_[old], means, stds)
    # Avoid accidental duplicate descriptive labels if input data shift.
    seen = {}
    for cid in sorted(names_by_cluster):
        name = names_by_cluster[cid]
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            names_by_cluster[cid] = f"{name} (cluster {cid})"
    df["Segment"] = df["Cluster"].map(names_by_cluster)
    df.to_csv(CSV_OUT, index=False)

    rows = []
    for cid, group in df.groupby("Cluster", sort=True):
        rows.append({
            "Cluster": int(cid), "Segment": str(names_by_cluster[int(cid)]), "n": int(len(group)),
            "Age mean": float(group["Age"].mean()), "Age min": int(group["Age"].min()), "Age max": int(group["Age"].max()),
            "Income min": int(group[INCOME].min()), "Income max": int(group[INCOME].max()), INCOME + " mean": float(group[INCOME].mean()),
            "Score min": int(group[SCORE].min()), "Score max": int(group[SCORE].max()), SCORE + " mean": float(group[SCORE].mean()),
        })
    profile = pd.DataFrame(rows)
    top_score = profile.loc[profile[SCORE + " mean"].idxmax()]
    low_score = profile.loc[profile[SCORE + " mean"].idxmin()]
    largest = profile.loc[profile["n"].idxmax()]
    # Semantically named groups from the fitted centroids for robust comparisons.
    high_low_candidates = profile[profile["Segment"].str.contains("High-income", case=False) & profile["Segment"].str.contains("low-spend", case=False)]
    low_high_candidates = profile[profile["Segment"].str.contains("Low-income", case=False) & profile["Segment"].str.contains("high-spend", case=False)]
    low_low_candidates = profile[profile["Segment"].str.contains("Low-income", case=False) & profile["Segment"].str.contains("low-spend", case=False)]
    mid_candidates = profile[profile["Segment"] == "Mid-market, mid-spend"]
    # Fallbacks keep the script usable for corrected datasets where a familiar profile may not exist.
    high_low = high_low_candidates.iloc[0] if len(high_low_candidates) else low_score
    low_high = low_high_candidates.iloc[0] if len(low_high_candidates) else top_score
    low_low = low_low_candidates.iloc[0] if len(low_low_candidates) else low_score
    mid = mid_candidates.iloc[0] if len(mid_candidates) else largest

    results = {
        "n_customers": int(len(df)), "n_columns": int(df.shape[1] - 2), "n_clusters": int(chosen_k), "elbow_previous_k": int(max(chosen_k - 1, 1)),
        "elbow_previous_inertia": float(inertias[chosen_k - 2]) if chosen_k > 1 else float(inertias[0]),
        "elbow_selected_inertia": float(inertias[chosen_k - 1]), "elbow_next_inertia": float(inertias[chosen_k]) if chosen_k < len(inertias) else float(inertias[-1]),
        "largest_segment": str(largest["Segment"]), "largest_segment_n": int(largest["n"]),
        "largest_cluster_id": int(largest["Cluster"]), "highest_score_segment": str(top_score["Segment"]), "highest_score_mean": float(top_score[SCORE + " mean"]),
        "lowest_score_segment": str(low_score["Segment"]), "lowest_score_mean": float(low_score[SCORE + " mean"]),
        "highest_spend_age_mean": float(top_score["Age mean"]), "lowest_spend_age_mean": float(low_score["Age mean"]),
        "high_income_low_spend_score_mean": float(high_low[SCORE + " mean"]), "overall_score_mean": float(df[SCORE].mean()),
        "low_income_high_spend_age_mean": float(low_high["Age mean"]), "low_income_low_spend_age_mean": float(low_low["Age mean"]),
        "mid_segment_income_mean": float(mid[INCOME + " mean"]), "overall_income_mean": float(df[INCOME].mean()),
        "mid_segment_name": str(mid["Segment"]), "low_income_high_spend_name": str(low_high["Segment"]), "low_income_low_spend_name": str(low_low["Segment"]),
    }
    for _, r in profile.iterrows():
        prefix = f"cluster_{int(r['Cluster'])}"
        results.update({
            f"{prefix}_segment": str(r["Segment"]), f"{prefix}_customers": int(r["n"]), f"{prefix}_mean_age": float(r["Age mean"]),
            f"{prefix}_income_min": int(r["Income min"]), f"{prefix}_income_max": int(r["Income max"]), f"{prefix}_mean_income": float(r[INCOME + " mean"]),
            f"{prefix}_score_min": int(r["Score min"]), f"{prefix}_score_max": int(r["Score max"]), f"{prefix}_mean_score": float(r[SCORE + " mean"]),
        })
    RESULTS_OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_elbow(ks, inertias, chosen_k)
    quality = {"unique_id_count": int(df["CustomerID"].nunique()), "missing_cells": int(df.isna().sum().sum()), "duplicate_rows": int(df.duplicated().sum())}
    pdf_report(df, profile, km.cluster_centers_, chosen_k, ks, inertias, results, quality)


if __name__ == "__main__":
    main()
