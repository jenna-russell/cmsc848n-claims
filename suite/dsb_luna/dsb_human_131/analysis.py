"""Mall Customers exploratory analysis and segmentation."""
import json
import os
import random

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-mall-customers")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, ttest_ind
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

random.seed(0)
sns.set_theme(style="whitegrid", context="notebook")

DATA_FILE = "data.csv"

def col_with(df, fragment):
    matches = [c for c in df.columns if fragment.lower() in c.lower()]
    if not matches:
        raise ValueError(f"Could not find a column containing {fragment!r}")
    return matches[0]

df = pd.read_csv(DATA_FILE)
age_col = col_with(df, "Age")
income_col = col_with(df, "Annual Income")
score_col = col_with(df, "Spending Score")
gender_col = col_with(df, "Gender")

# Numerical distributions; CustomerID is an identifier and is excluded.
num_cols = [age_col, income_col, score_col]
fig, axes = plt.subplots(1, len(num_cols), figsize=(15, 4))
for ax, col in zip(axes, num_cols):
    sns.histplot(data=df, x=col, bins="auto", kde=True, ax=ax, color="#4C78A8")
    ax.set_title(col)
    ax.set_ylabel("Customer count")
fig.tight_layout()
fig.savefig("histograms.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# Frequency of each categorical variable.
cat_cols = list(df.select_dtypes(include=["object", "category", "bool"]).columns)
if not cat_cols:
    cat_cols = [gender_col]
fig, axes = plt.subplots(1, len(cat_cols), figsize=(6 * len(cat_cols), 4), squeeze=False)
for ax, col in zip(axes[0], cat_cols):
    counts = df[col].astype(str).value_counts(dropna=False).sort_index()
    sns.barplot(x=counts.index, y=counts.values, ax=ax, color="#F58518")
    ax.set_title(f"Frequency of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Customer count")
    ax.tick_params(axis="x", rotation=25)
fig.tight_layout()
fig.savefig("barplots.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# Income and score association.
fig, ax = plt.subplots(figsize=(7, 5))
sns.scatterplot(data=df, x=income_col, y=score_col, hue=gender_col, alpha=0.8, s=55, ax=ax)
ax.set_title("Annual income and spending score")
fig.tight_layout()
fig.savefig("scatter_income_spending.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# Fixed age bands support interpretable age-group comparisons.
age_edges = [0, 29, 39, 49, float("inf")]
age_labels = ["18-29", "30-39", "40-49", "50+"]
df["_age_band"] = pd.cut(df[age_col], bins=age_edges, labels=age_labels, include_lowest=True)
age_means = df.groupby("_age_band", observed=False)[score_col].mean()

# Five reproducible income/spending segments, fitted after scaling both measures.
cluster_features = df[[income_col, score_col]].astype(float)
scaler = StandardScaler()
scaled = scaler.fit_transform(cluster_features)
n_clusters = min(5, len(df))
model = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
raw_cluster = model.fit_predict(scaled)
df["_cluster"] = raw_cluster
centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=[income_col, score_col])
# Name segment tiers by income-center order so the labels are interpretable.
income_order = centers[income_col].sort_values().index.tolist()
tier_for_cluster = {cluster_id: rank + 1 for rank, cluster_id in enumerate(income_order)}
df["_income_tier"] = df["_cluster"].map(tier_for_cluster)
df["_cluster_label"] = df["_cluster"].astype(str)

# Pairwise numerical relationships, colored by income/spending segment.
pair = sns.pairplot(df, vars=num_cols, hue="_cluster_label", diag_kind="hist", plot_kws={"alpha": 0.75, "s": 32})
pair.fig.suptitle("Numerical feature relationships by income/spending segment", y=1.02)
pair.savefig("pairplot.png", dpi=160, bbox_inches="tight")
plt.close(pair.fig)

# Statistical summaries used in the written report.
age_a = df.loc[df["_age_band"] == "30-39", score_col].astype(float)
age_b = df.loc[df["_age_band"] == "40-49", score_col].astype(float)
if len(age_a) >= 2 and len(age_b) >= 2:
    age_test_p = float(ttest_ind(age_a, age_b, equal_var=False, nan_policy="omit").pvalue)
else:
    age_test_p = 1.0
corr_r, corr_p = pearsonr(df[income_col].astype(float), df[score_col].astype(float))
tier1_score = float(df.loc[df["_income_tier"] == 1, score_col].mean())
tier5_score = float(df.loc[df["_income_tier"] == n_clusters, score_col].mean())
valid_age_means = age_means.dropna()
top_age_band = str(valid_age_means.idxmax())

results = {
    "n_customers": int(len(df)),
    "mean_spending_age_30_39": float(age_means.loc["30-39"]),
    "mean_spending_age_40_49": float(age_means.loc["40-49"]),
    "age_30_39_vs_40_49_welch_p": float(age_test_p),
    "top_spending_age_band": top_age_band,
    "top_age_band_mean_spending": float(valid_age_means.max()),
    "income_spending_pearson_r": float(corr_r),
    "income_spending_pearson_p": float(corr_p),
    "mean_spending_income_tier_1": tier1_score,
    "mean_spending_income_tier_5": tier5_score,
}
with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, allow_nan=False)
