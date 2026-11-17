#!/usr/bin/env python3
"""Reproducible mining, clustering, and reporting for the UCI credit-default data."""
from pathlib import Path
import json
import os
import warnings

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mplconfig"))
# The container's inherited OpenBLAS thread setting can exceed its runtime
# metadata limit; a single thread is sufficient for this workload and stable.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

SEED = 0
ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "default of credit card clients.xls"


def read_data():
    df = pd.read_excel(INPUT, header=1)
    df.columns = [str(c).strip() for c in df.columns]
    target = "default payment next month"
    df = df.dropna(subset=[target]).copy()
    df[target] = df[target].astype(int)
    return df, target


def categorize(df, target):
    """A compact, human-readable transaction vocabulary for Apriori mining."""
    trans = pd.DataFrame(index=df.index)
    trans["default"] = np.where(df[target].eq(1), "default=yes", "default=no")
    trans["sex"] = "sex=" + df["SEX"].map({1: "male", 2: "female"}).fillna("other").astype(str)
    edu = df["EDUCATION"].map({1: "graduate", 2: "university", 3: "high_school", 4: "other"}).fillna("unknown")
    trans["education"] = "education=" + edu.astype(str)
    marriage = df["MARRIAGE"].map({1: "married", 2: "single", 3: "other"}).fillna("unknown")
    trans["marriage"] = "marriage=" + marriage.astype(str)
    trans["age"] = "age=" + pd.cut(df["AGE"], [0, 25, 35, 45, 55, np.inf], labels=["18-25", "26-35", "36-45", "46-55", "56+"]).astype(str)
    trans["credit_limit"] = "credit_limit=" + pd.cut(df["LIMIT_BAL"], [-np.inf, 50000, 150000, 300000, np.inf], labels=["<=50k", "50-150k", "150-300k", ">300k"]).astype(str)
    for col, name in [("PAY_0", "repayment_current"), ("PAY_2", "repayment_prior")]:
        vals = pd.to_numeric(df[col], errors="coerce").fillna(-9)
        labels = np.select([vals.le(0), vals.eq(1), vals.eq(2), vals.ge(3)], ["current_or_ahead", "1_month_late", "2_months_late", "3plus_months_late"], default="unknown")
        trans[name] = name + "=" + labels
    trans["bill_amount"] = "bill_amount=" + pd.cut(df["BILL_AMT1"], [-np.inf, 0, 10000, 50000, np.inf], labels=["credit_or_zero", "1-10k", "10-50k", ">50k"]).astype(str)
    trans["payment_amount"] = "payment_amount=" + pd.cut(df["PAY_AMT1"], [-np.inf, 0, 1000, 10000, np.inf], labels=["zero", "1-1k", "1-10k", ">10k"]).astype(str)
    return trans


def mine_itemsets(trans, min_support=0.01, max_size=3):
    rows = []
    n = len(trans)
    item_masks = {str(item): trans.eq(item).any(axis=1).to_numpy() for item in pd.unique(trans.to_numpy().ravel())}
    current = {frozenset([k]): v for k, v in item_masks.items() if v.sum() / n >= min_support}
    all_freq = dict(current)
    for size in range(2, max_size + 1):
        prev = list(current)
        candidates = set()
        prev_set = set(prev)
        for i in range(len(prev)):
            for j in range(i + 1, len(prev)):
                union = prev[i] | prev[j]
                if len(union) == size and all(frozenset(s) in prev_set for s in __import__('itertools').combinations(union, size - 1)):
                    candidates.add(union)
        nxt = {}
        for cand in candidates:
            # Intersect item masks; items are unique to their source feature.
            mask = np.ones(n, dtype=bool)
            for item in cand:
                mask &= item_masks[item]
                if not mask.any():
                    break
            support_count = int(mask.sum())
            if support_count / n >= min_support:
                nxt[cand] = mask
        current = nxt
        all_freq.update(current)
    out = []
    for itemset, mask in all_freq.items():
        support_count = int(mask.sum())
        out.append({"itemset": " AND ".join(sorted(itemset)), "length": len(itemset), "support_count": support_count, "support": support_count / n})
    itemsets_df = pd.DataFrame(out).sort_values(["length", "support_count", "itemset"], ascending=[True, False, True])

    default_item = "default=yes"
    base_rate = float(trans["default"].eq(default_item).mean())
    rules = []
    for itemset, mask in all_freq.items():
        if len(itemset) < 2 or default_item not in itemset:
            continue
        ant = itemset - {default_item}
        ant_mask = np.ones(n, dtype=bool)
        for item in ant:
            ant_mask &= item_masks[item]
        ant_count = int(ant_mask.sum())
        joint_count = int(mask.sum())
        if ant_count == 0:
            continue
        confidence = joint_count / ant_count
        support = joint_count / n
        lift = confidence / base_rate if base_rate else 0
        if support >= min_support and confidence > base_rate:
            rules.append({"antecedent": " AND ".join(sorted(ant)), "consequent": default_item,
                          "support_count": joint_count, "support": support,
                          "confidence": confidence, "lift": lift,
                          "leverage": support - (ant_count / n) * base_rate,
                          "conviction": ((1 - base_rate) / (1 - confidence)) if confidence < 1 else float("inf")})
    rules_df = pd.DataFrame(rules)
    if not rules_df.empty:
        rules_df = rules_df.sort_values(["lift", "confidence", "support"], ascending=False)
    return itemsets_df, rules_df


def elbow_kmeans(df):
    # Log transform nonnegative money amounts to reduce extreme skew; then standardize.
    features = ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay_cols = [f"PAY_AMT{i}" for i in range(1, 7)]
    x = df[features + bill_cols + pay_cols].astype(float).copy()
    for col in ["LIMIT_BAL"] + bill_cols + pay_cols:
        x[col] = np.sign(x[col]) * np.log1p(np.abs(x[col]))
    scaled = StandardScaler().fit_transform(x)
    ks = list(range(2, 9))
    inertias = []
    models = {}
    for k in ks:
        model = KMeans(n_clusters=k, random_state=SEED, n_init=10, max_iter=300, algorithm="lloyd")
        model.fit(scaled)
        inertias.append(float(model.inertia_))
        models[k] = model
    # Elbow: point with maximum perpendicular distance from the endpoint line.
    pts = np.column_stack([np.asarray(ks, dtype=float), np.asarray(inertias, dtype=float)])
    a, b = pts[0], pts[-1]
    direction = b - a
    offsets = pts - a
    distances = np.abs(direction[0] * offsets[:, 1] - direction[1] * offsets[:, 0]) / np.linalg.norm(direction)
    elbow_k = int(ks[int(np.argmax(distances))])
    labels = models[elbow_k].labels_
    return ks, inertias, elbow_k, labels


def write_elbow(ks, inertias, elbow_k):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, inertias, marker="o", linewidth=2, color="#2b6f9c")
    ax.axvline(elbow_k, linestyle="--", color="#c44e52", label=f"Selected elbow: k={elbow_k}")
    ax.scatter([elbow_k], [inertias[ks.index(elbow_k)]], color="#c44e52", zorder=3)
    ax.set(title="K-means elbow method", xlabel="Number of clusters (k)", ylabel="Within-cluster sum of squares")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(ROOT / "elbow_method.png", dpi=160)
    plt.close(fig)


def cramers_v(a, b):
    tab = pd.crosstab(a, b)
    chi2 = chi2_contingency(tab, correction=False)[0]
    n = tab.to_numpy().sum()
    r, c = tab.shape
    return float(np.sqrt(chi2 / (n * max(1, min(r - 1, c - 1)))))


def make_pdfs(results, rules, segments):
    def p_text(value):
        return "<0.001" if value < 0.001 else f"{value:.3g}"
    p = ROOT / "pattern_analysis_report.pdf"
    with PdfPages(p) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69)); fig.patch.set_facecolor("white")
        fig.text(.08, .94, "Credit Card Default: Pattern Analysis", fontsize=19, weight="bold")
        text = (
            f"Dataset: {results['n_clients']:,} Taiwanese credit card clients; target prevalence: {results['default_rate']:.1%}.\n\n"
            f"Approach. Rule mining used interpretable bins for demographics, credit limit, first and prior repayment status, "
            f"first bill and first payment. Frequent itemsets use minimum support 1% and sizes up to three; rules shown predict default=yes. "
            f"Clustering uses standardized credit limit, age, six repayment statuses, six bills and six payments. Money features were log transformed.\n\n"
            f"Strongest default-associated single feature by Cramer's V: {results['top_associated_feature']} (V={results['top_association_cramers_v']:.3f}).\n"
            f"Customers at least one month late on the current repayment had default rate {results['late_current_default_rate']:.1%}; "
            f"those current or ahead had rate {results['current_or_ahead_default_rate']:.1%} (difference {results['late_vs_current_default_gap_pp']:.1f} percentage points; "
            f"chi-square p={p_text(results['repayment_chi_square_p'])}).\n\n"
            f"Highest-lift mined rule: {results['top_rule_antecedent']} → default=yes; support {results['top_rule_support']:.1%}, "
            f"confidence {results['top_rule_confidence']:.1%}, lift {results['top_rule_lift']:.2f}. Lift compares rule confidence with the overall default rate.\n\n"
            f"Interpretation. Delinquent repayment status is a salient signal of subsequent default, while rule support indicates how common a pattern is in this sample. "
            f"Association rules are descriptive and do not establish causation. Rare bins and extreme payment/bill values can produce high lift with limited coverage. "
            f"Nonstandard education and marital codes remain identifiable as 'other' or 'unknown' rule items; negative money entries are retained through signed-log transformation for clustering.\n\n"
            f"Outlier note. Using Tukey fences separately across credit limit, bills and payments, {results['n_monetary_outlier_clients']:,} clients had at least one flagged monetary value. "
            f"The log transform limits the influence of long-tailed monetary values in K-means; it does not remove unusual records. "
            f"The output CSVs retain original row IDs to support review."
        )
        fig.text(.08, .88, text, fontsize=10.5, va="top", linespacing=1.45, wrap=True)
        fig.text(.08, .035, "Generated from the supplied workbook by analysis.py; all rule and rate statistics are computed from the input.", fontsize=8, color="#555")
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        # Additional table page of top rules.
        fig, ax = plt.subplots(figsize=(11.69, 8.27)); ax.axis("off")
        ax.set_title("Highest-lift rules with default=yes as consequent", fontsize=16, pad=18)
        if len(rules):
            show = rules.head(12)[["antecedent", "support", "confidence", "lift"]].copy()
            for col in ["support", "confidence"]: show[col] = show[col].map(lambda x: f"{x:.1%}")
            show["lift"] = show["lift"].map(lambda x: f"{x:.2f}")
            table = ax.table(cellText=show.values, colLabels=["Antecedent", "Support", "Confidence", "Lift"], loc="center", cellLoc="left")
            table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1, 1.6)
        else:
            ax.text(.1, .5, "No rule met the minimum support and confidence-above-baseline criteria.")
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

    with PdfPages(ROOT / "client_segments_analysis.pdf") as pdf:
        fig = plt.figure(figsize=(8.27, 11.69)); fig.patch.set_facecolor("white")
        fig.text(.08, .94, "Client Segments and Risk Profile", fontsize=19, weight="bold")
        fig.text(.08, .88,
                 f"K-means selected k={results['selected_k']} by maximum perpendicular distance from the line joining the k=2 and k=8 inertia endpoints. "
                 f"Inputs were standardized after signed log transformation of money variables. Segment default rates are descriptive.\n\n"
            f"Highest observed segment risk: {results['highest_risk_segment']} at {results['highest_risk_segment_default_rate']:.1%} default. "
                 f"Lowest observed segment risk: {results['lowest_risk_segment']} at {results['lowest_risk_segment_default_rate']:.1%}.\n\n"
                 "Segment profiles below report averages in original units; repayment fields are the modal coded repayment status within each segment. "
                 "The cluster IDs are arbitrary K-means labels. Risk level refers to the observed share with default payment next month=1, not an individual prediction.",
                 fontsize=10.5, va="top", linespacing=1.45, wrap=True)
        fig.text(.08, .68, "Segment profile table", fontsize=13, weight="bold")
        cols = ["cluster", "n_clients", "default_rate", "mean_limit_bal", "mean_age", "mean_bill_amt1", "mean_pay_amt1", "mode_pay_0"]
        view = segments[cols].copy()
        view["default_rate"] = view["default_rate"].map(lambda x: f"{x:.1%}")
        for c in ["mean_limit_bal", "mean_bill_amt1", "mean_pay_amt1"]: view[c] = view[c].map(lambda x: f"{x:,.0f}")
        table = plt.table(cellText=view.values, colLabels=["Cluster", "Clients", "Default", "Mean limit", "Mean age", "Mean bill 1", "Mean pay 1", "Mode PAY_0"], bbox=[.05, .30, .9, .3], cellLoc="center")
        table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1, 1.5)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8.27, 5.5))
        ax.bar(segments["cluster"], segments["default_rate"] * 100, color="#4c87a8")
        ax.set(xlabel="K-means cluster", ylabel="Observed default rate (%)", title="Default rate by client segment")
        ax.grid(axis="y", alpha=.25); fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


def main():
    df, target = read_data()
    trans = categorize(df, target)
    itemsets, rules = mine_itemsets(trans)
    itemsets.to_csv(ROOT / "frequent_itemsets.csv", index=False)
    rules.to_csv(ROOT / "association_rules.csv", index=False)

    ks, inertias, selected_k, labels = elbow_kmeans(df)
    write_elbow(ks, inertias, selected_k)
    out = pd.DataFrame({"ID": df["ID"].astype(int), "cluster": labels.astype(int), "default": df[target].astype(int)})
    out.to_csv(ROOT / "kmeans_clusters.csv", index=False)
    seg_rows = []
    for cid in sorted(np.unique(labels)):
        part = df.loc[labels == cid]
        seg_rows.append({"cluster": int(cid), "n_clients": int(len(part)), "default_rate": float(part[target].mean()),
                         "mean_limit_bal": float(part["LIMIT_BAL"].mean()), "mean_age": float(part["AGE"].mean()),
                         "mean_bill_amt1": float(part["BILL_AMT1"].mean()), "mean_pay_amt1": float(part["PAY_AMT1"].mean()),
                         "mode_pay_0": str(part["PAY_0"].mode().iloc[0])})
    segments = pd.DataFrame(seg_rows).sort_values("cluster")

    pay_late = df["PAY_0"] > 0
    late_rate = float(df.loc[pay_late, target].mean())
    current_rate = float(df.loc[~pay_late, target].mean())
    repayment_p = float(chi2_contingency(pd.crosstab(pay_late, df[target]), correction=False)[1])
    female_rate = float(df.loc[df["SEX"].eq(2), target].mean())
    male_rate = float(df.loc[df["SEX"].eq(1), target].mean())
    sex_p = float(chi2_contingency(pd.crosstab(df["SEX"], df[target]), correction=False)[1])
    low_limit_rate = float(df.loc[df["LIMIT_BAL"].le(50000), target].mean())
    high_limit_rate = float(df.loc[df["LIMIT_BAL"].gt(300000), target].mean())
    limit_p = float(chi2_contingency(pd.crosstab(df["LIMIT_BAL"].le(50000), df[target]), correction=False)[1])
    feature_vs_target = {}
    for col in ["SEX", "EDUCATION", "MARRIAGE", "AGE", "LIMIT_BAL", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        if col == "AGE":
            groups = pd.cut(df[col], [0, 25, 35, 45, 55, np.inf])
        elif col == "LIMIT_BAL":
            groups = pd.cut(df[col], [-np.inf, 50000, 150000, 300000, np.inf])
        else:
            groups = df[col]
        feature_vs_target[col] = cramers_v(groups, df[target])
    top_feature = max(feature_vs_target, key=feature_vs_target.get)
    cluster_rates = segments.set_index("cluster")["default_rate"]
    hi = int(cluster_rates.idxmax()); lo = int(cluster_rates.idxmin())
    best_rule = rules.iloc[0] if not rules.empty else {"antecedent": "no supported pattern", "support": 0.0, "confidence": 0.0, "lift": 0.0}
    # A simple outlier count is based on Tukey fences across the money inputs used for clustering.
    money_cols = ["LIMIT_BAL"] + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
    outlier_any = np.zeros(len(df), dtype=bool)
    for col in money_cols:
        q1, q3 = df[col].quantile([.25, .75]); iqr = q3 - q1
        outlier_any |= ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).to_numpy()
    result = {
        "n_clients": int(len(df)), "default_rate": float(df[target].mean()),
        "top_associated_feature": str(top_feature), "top_association_cramers_v": float(feature_vs_target[top_feature]),
        "late_current_default_rate": late_rate, "current_or_ahead_default_rate": current_rate,
        "late_vs_current_default_gap_pp": float((late_rate - current_rate) * 100), "repayment_chi_square_p": repayment_p,
        "female_default_rate": female_rate, "male_default_rate": male_rate, "sex_chi_square_p": sex_p,
        "low_limit_default_rate": low_limit_rate, "high_limit_default_rate": high_limit_rate,
        "limit_chi_square_p": limit_p,
        "top_rule_antecedent": str(best_rule["antecedent"]), "top_rule_support": float(best_rule["support"]),
        "top_rule_confidence": float(best_rule["confidence"]), "top_rule_lift": float(best_rule["lift"]),
        "selected_k": int(selected_k), "highest_risk_segment": str(f"Cluster {hi}"),
        "highest_risk_segment_default_rate": float(cluster_rates.loc[hi]),
        "lowest_risk_segment": str(f"Cluster {lo}"), "lowest_risk_segment_default_rate": float(cluster_rates.loc[lo]),
        "inertia_k2": float(inertias[ks.index(2)]), "inertia_k8": float(inertias[ks.index(8)]),
        "n_monetary_outlier_clients": int(outlier_any.sum()),
        "n_frequent_itemsets": int(len(itemsets)), "n_default_rules": int(len(rules)),
    }
    with open(ROOT / "results.json", "w") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    make_pdfs(result, rules, segments)


if __name__ == "__main__":
    main()
