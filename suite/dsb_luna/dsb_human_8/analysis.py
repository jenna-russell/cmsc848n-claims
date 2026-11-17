#!/usr/bin/env python3
"""Reproducible analysis of the 2015–2019 World Happiness Report files."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("MPLBACKEND", "Agg")
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import ttest_ind
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore", category=FutureWarning)
SEED = 0
YEARS = range(2015, 2020)
BASE = Path(__file__).resolve().parent
FEATURES = ["gdp_per_capita", "social_support", "life_expectancy", "freedom", "corruption", "generosity"]
METRICS = FEATURES + ["happiness_score"]


def read_year(year):
    d = pd.read_csv(BASE / f"{year}.csv")
    maps = {
        2015: {"Country":"country", "Region":"region", "Happiness Rank":"rank", "Happiness Score":"happiness_score", "Economy (GDP per Capita)":"gdp_per_capita", "Family":"social_support", "Health (Life Expectancy)":"life_expectancy", "Freedom":"freedom", "Trust (Government Corruption)":"corruption", "Generosity":"generosity"},
        2016: {"Country":"country", "Region":"region", "Happiness Rank":"rank", "Happiness Score":"happiness_score", "Economy (GDP per Capita)":"gdp_per_capita", "Family":"social_support", "Health (Life Expectancy)":"life_expectancy", "Freedom":"freedom", "Trust (Government Corruption)":"corruption", "Generosity":"generosity"},
        2017: {"Country":"country", "Happiness.Rank":"rank", "Happiness.Score":"happiness_score", "Economy..GDP.per.Capita.":"gdp_per_capita", "Family":"social_support", "Health..Life.Expectancy.":"life_expectancy", "Freedom":"freedom", "Trust..Government.Corruption.":"corruption", "Generosity":"generosity"},
        2018: {"Country or region":"country", "Overall rank":"rank", "Score":"happiness_score", "GDP per capita":"gdp_per_capita", "Social support":"social_support", "Healthy life expectancy":"life_expectancy", "Freedom to make life choices":"freedom", "Perceptions of corruption":"corruption", "Generosity":"generosity"},
        2019: {"Country or region":"country", "Overall rank":"rank", "Score":"happiness_score", "GDP per capita":"gdp_per_capita", "Social support":"social_support", "Healthy life expectancy":"life_expectancy", "Freedom to make life choices":"freedom", "Perceptions of corruption":"corruption", "Generosity":"generosity"},
    }
    d = d.rename(columns=maps[year])
    for c in ["country", "region", "rank"] + METRICS:
        if c not in d.columns:
            d[c] = np.nan
    d["country"] = d["country"].astype(str).str.strip()
    d["region"] = d["region"].astype("string").str.strip()
    d["year"] = int(year)
    return d[["country", "region", "year", "rank"] + METRICS]


def main():
    raw = pd.concat([read_year(y) for y in YEARS], ignore_index=True)
    rows_read = len(raw)
    raw["region"] = raw.groupby("country")["region"].transform(lambda s: s.ffill().bfill()).fillna("Unknown")
    # Exact country-year duplicates are removed, keeping the first source row.
    raw = raw.drop_duplicates(subset=["country", "year"], keep="first").copy()
    raw["region"] = raw["region"].replace({"<NA>": "Unknown", "nan": "Unknown", "": "Unknown"})
    missing_before = int(raw[METRICS].isna().sum().sum())
    # Median imputation is within year, falling back to the full dataset median.
    for col in METRICS:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
        raw[col] = raw[col].fillna(raw.groupby("year")[col].transform("median"))
        raw[col] = raw[col].fillna(raw[col].median())
    raw["rank"] = pd.to_numeric(raw["rank"], errors="coerce")
    raw["rank"] = raw["rank"].fillna(raw.groupby("year")["rank"].transform("median"))
    raw["rank"] = raw["rank"].fillna(raw["rank"].median()).round().astype(int)
    # Stable, inspectable one-hot encoding for the categorical region field.
    region_dummies = pd.get_dummies(raw["region"], prefix="region", dtype=int)
    clean = pd.concat([raw.reset_index(drop=True), region_dummies.reset_index(drop=True)], axis=1)
    clean.to_csv(BASE / "cleaned_data.csv", index=False)

    # Select k via maximum silhouette over a bounded, deterministic range.
    X = clean[FEATURES].astype(float).to_numpy()
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    candidates = []
    for k in range(2, min(7, len(clean) - 1)):
        model = KMeans(n_clusters=k, random_state=SEED, n_init=20)
        labels = model.fit_predict(Xs)
        candidates.append((silhouette_score(Xs, labels), k, labels, model))
    sil, best_k, labels, model = max(candidates, key=lambda x: (x[0], -x[1]))
    clean["cluster"] = labels.astype(int)
    clus = clean[["country", "region", "year", "happiness_score"] + FEATURES + ["cluster"]].copy()
    clus.to_csv(BASE / "clusters.csv", index=False)
    cluster_summary = clus.groupby("cluster").agg(n_country_years=("country", "size"), mean_score=("happiness_score", "mean"), mean_gdp=("gdp_per_capita", "mean"), mean_social_support=("social_support", "mean"), mean_life_expectancy=("life_expectancy", "mean"), mean_freedom=("freedom", "mean"), mean_corruption=("corruption", "mean"), mean_generosity=("generosity", "mean")).reset_index()

    # Quantile-bin every component, then evaluate single-feature rules predicting high happiness.
    bins = pd.DataFrame(index=clean.index)
    for f in FEATURES + ["happiness_score"]:
        bins[f] = pd.qcut(clean[f].rank(method="first"), q=3, labels=["low", "mid", "high"])
    high_happiness = bins["happiness_score"].eq("high")
    rule_rows = []
    n = len(bins)
    for f in FEATURES:
        for level in ["low", "mid", "high"]:
            antecedent = bins[f].eq(level)
            support = float((antecedent & high_happiness).sum() / n)
            antecedent_support = float(antecedent.mean())
            confidence = float((antecedent & high_happiness).sum() / max(1, antecedent.sum()))
            base_rate = float(high_happiness.mean())
            rule_rows.append({"antecedent": f"{f}={level}", "consequent": "happiness_score=high", "support": support, "confidence": confidence, "lift": confidence / base_rate if base_rate else np.nan, "antecedent_support": antecedent_support, "n": int(antecedent.sum())})
    rules = pd.DataFrame(rule_rows).sort_values(["lift", "confidence"], ascending=False)
    rules.to_csv(BASE / "association_rules.csv", index=False)

    # Pattern summary: yearly/regional means, correlations, model coefficients, and extremes.
    regional = clean.groupby("region").agg(n_country_years=("country", "size"), mean_happiness=("happiness_score", "mean"), median_happiness=("happiness_score", "median")).reset_index().sort_values("mean_happiness", ascending=False)
    yearly = clean.groupby("year").agg(n_country_years=("country", "size"), mean_happiness=("happiness_score", "mean"), median_happiness=("happiness_score", "median")).reset_index()
    corr = clean[FEATURES + ["happiness_score"]].corr(numeric_only=True)["happiness_score"].drop("happiness_score").sort_values(ascending=False)
    lr = LinearRegression().fit(StandardScaler().fit_transform(clean[FEATURES]), clean["happiness_score"])
    coef = pd.Series(lr.coef_, index=FEATURES).sort_values(key=lambda s: s.abs(), ascending=False)
    rows = []
    for _, r in regional.iterrows():
        rows.append({"analysis":"regional_mean", "group":str(r["region"]), "metric":"happiness_score", "value":float(r["mean_happiness"]), "n":int(r["n_country_years"]), "detail":"regional mean across available country-year observations"})
    for _, r in yearly.iterrows():
        rows.append({"analysis":"yearly_mean", "group":str(int(r["year"])), "metric":"happiness_score", "value":float(r["mean_happiness"]), "n":int(r["n_country_years"]), "detail":"yearly mean"})
    for f, v in corr.items():
        rows.append({"analysis":"pearson_correlation", "group":str(f), "metric":"happiness_score", "value":float(v), "n":int(len(clean)), "detail":"correlation with happiness score"})
    for f, v in coef.items():
        rows.append({"analysis":"standardized_linear_coefficient", "group":str(f), "metric":"happiness_score", "value":float(v), "n":int(len(clean)), "detail":"OLS coefficient after standardizing predictors; descriptive, not causal"})
    for _, r in clean.nlargest(10, "happiness_score")[["country", "year", "happiness_score"]].iterrows():
        rows.append({"analysis":"highest_observation", "group":str(r["country"]), "metric":"happiness_score", "value":float(r["happiness_score"]), "n":1, "detail":f"year={int(r['year'])}"})
    for _, r in clean.nsmallest(10, "happiness_score")[["country", "year", "happiness_score"]].iterrows():
        rows.append({"analysis":"lowest_observation", "group":str(r["country"]), "metric":"happiness_score", "value":float(r["happiness_score"]), "n":1, "detail":f"year={int(r['year'])}"})
    pd.DataFrame(rows).to_csv(BASE / "pattern_analysis.csv", index=False)

    # Reusable figures.
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, f in zip(axes.flat, FEATURES):
        sns.regplot(data=clean, x=f, y="happiness_score", ax=ax, scatter_kws={"s":15,"alpha":0.38}, line_kws={"color":"#d95f02"}, ci=None)
        ax.set_title(f.replace("_", " ").title())
    fig.suptitle("Happiness score and its comparable components, 2015–2019", fontsize=15)
    fig.tight_layout()
    fig.savefig(BASE / "scatter_plot.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(clean[FEATURES + ["happiness_score"]].corr(), annot=True, fmt=".2f", cmap="vlag", center=0, square=True, ax=ax)
    ax.set_title("Correlations among happiness score components")
    fig.tight_layout()
    fig.savefig(BASE / "heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    pca = __import__("sklearn.decomposition", fromlist=["PCA"]).PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(9, 6))
    pts = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=23, alpha=.72)
    ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})", ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})", title=f"K-means country-year clusters (k={best_k})")
    fig.colorbar(pts, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(BASE / "cluster_plot.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Data-backed values used verbatim by report.json templates.
    low_gdp = clean.loc[bins["gdp_per_capita"].eq("low"), "happiness_score"].to_numpy()
    high_gdp = clean.loc[bins["gdp_per_capita"].eq("high"), "happiness_score"].to_numpy()
    low_social = clean.loc[bins["social_support"].eq("low"), "happiness_score"].to_numpy()
    high_social = clean.loc[bins["social_support"].eq("high"), "happiness_score"].to_numpy()
    low_life = clean.loc[bins["life_expectancy"].eq("low"), "happiness_score"].to_numpy()
    high_life = clean.loc[bins["life_expectancy"].eq("high"), "happiness_score"].to_numpy()
    # Same-country comparison across endpoints where both observations are present.
    wide = clean.pivot_table(index="country", columns="year", values="happiness_score", aggfunc="mean").dropna(subset=[2015, 2019])
    r = {
        "n_observations": int(len(clean)), "n_countries": int(clean.country.nunique()), "n_years": int(clean.year.nunique()),
        "rows_read": int(rows_read), "duplicates_removed": int(rows_read-len(clean)), "missing_component_values_before_imputation": int(missing_before),
        "kmeans_k": int(best_k), "kmeans_silhouette": float(sil), "top_cluster_mean_score": float(cluster_summary.mean_score.max()),
        "mean_score_high_gdp": float(np.mean(high_gdp)), "mean_score_low_gdp": float(np.mean(low_gdp)),
        "gdp_high_low_p": float(ttest_ind(high_gdp, low_gdp, equal_var=False).pvalue),
        "mean_score_high_social_support": float(np.mean(high_social)), "mean_score_low_social_support": float(np.mean(low_social)),
        "social_support_high_low_p": float(ttest_ind(high_social, low_social, equal_var=False).pvalue),
        "mean_score_high_life_expectancy": float(np.mean(high_life)), "mean_score_low_life_expectancy": float(np.mean(low_life)),
        "life_expectancy_high_low_p": float(ttest_ind(high_life, low_life, equal_var=False).pvalue),
        "mean_score_2015_paired": float(wide[2015].mean()), "mean_score_2019_paired": float(wide[2019].mean()),
        "paired_year_difference_p": float(ttest_ind(wide[2019], wide[2015], equal_var=False).pvalue),
        "top_region": str(regional.iloc[0]["region"]), "top_region_mean_score": float(regional.iloc[0]["mean_happiness"]),
        "runner_up_region": str(regional.iloc[1]["region"]), "runner_up_region_mean_score": float(regional.iloc[1]["mean_happiness"]),
        "strongest_correlated_feature": str(corr.index[0]), "strongest_feature_correlation": float(corr.iloc[0]),
        "top_rule": str(rules.iloc[0]["antecedent"]), "top_rule_lift": float(rules.iloc[0]["lift"]), "top_rule_confidence": float(rules.iloc[0]["confidence"]),
        "region_unknown_share": float((clean.region == "Unknown").mean()), "years_paired_n": int(len(wide)),
    }
    with open(BASE / "results.json", "w") as f:
        json.dump(r, f, indent=2, allow_nan=False)

    # PDF report, assembled from this run's summaries and saved charts.
    pdfpath = BASE / "happiness_analysis_report.pdf"
    cluster_text = " ".join(
        f"Cluster {int(x.cluster)} contains {int(x.n_country_years)} observations with mean happiness {x.mean_score:.2f}."
        for x in cluster_summary.itertuples(index=False)
    )
    rules_text = "Leading rules: " + "; ".join(
        f"{x.antecedent} (support {x.support:.1%}, confidence {x.confidence:.1%}, lift {x.lift:.2f})"
        for x in rules.head(5).itertuples(index=False)
    ) + "."
    regions_text = "Highest regional means: " + "; ".join(
        f"{x.region} {x.mean_happiness:.2f} (n={int(x.n_country_years)})"
        for x in regional.head(3).itertuples(index=False)
    ) + "."
    with PdfPages(pdfpath) as pdf:
        def page(title, paragraphs, image=None, table=None):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(.08, .95, title, fontsize=19, weight="bold", va="top")
            y = .90
            for para in paragraphs:
                fig.text(.08, y, para, fontsize=10.5, va="top", wrap=True)
                y -= .075 + .014 * max(0, len(para)//120)
            if table is not None:
                ax = fig.add_axes([.08, max(.12, y-.02), .84, min(.30, .04*(len(table)+1))])
                ax.axis("off")
                t = ax.table(cellText=table.values, colLabels=table.columns, loc="upper left", cellLoc="left")
                t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.35)
            if image:
                ax = fig.add_axes([.1, .13, .8, .47])
                ax.imshow(plt.imread(BASE / image)); ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        page("World Happiness Report | 2015–2019", [
            f"This analysis combines {len(clean)} country-year observations from {clean.country.nunique()} countries over five annual files. Happiness scores remain on the source scale; the comparable component indicators are GDP per capita, social support, healthy life expectancy, freedom, corruption perceptions, and generosity.",
            f"Across years, the highest regional mean is {r['top_region']} ({r['top_region_mean_score']:.3f}); the strongest component correlation with happiness score is {r['strongest_correlated_feature'].replace('_',' ')} (r={r['strongest_feature_correlation']:.3f}). These are associations in observational country-level reports, not causal estimates.",
            f"K-means selected k={best_k} by the best silhouette score among k=2–6 (silhouette={sil:.3f}). Association rules describe how often component terciles co-occur with the highest happiness-score tercile.",
        ], "scatter_plot.png")
        page("Cleaning and method", [
            f"Schema harmonization maps each year's source headers to common names. Country and year form the row key; {rows_read-len(clean)} duplicate country-year rows were removed. Country labels are trimmed. Numeric metrics were coerced to numeric and missing values imputed with the within-year median, falling back to the overall median. {missing_before} component cells were missing before imputation.",
            "Region was carried forward from the earliest source year that supplied a label for that country; unavailable labels are Unknown. Region is retained as a category and represented by one-hot columns in cleaned_data.csv. Source-specific uncertainty bounds and decomposition residuals were excluded because they are not comparable across all years.",
            "Clustering standardizes the six comparable components before deterministic K-means; k is selected by silhouette. Rule mining discretizes each metric into equal-frequency terciles and calculates support, confidence, and lift for each single-feature antecedent predicting the high happiness tercile. Welch tests compare independent high versus low component terciles. These summaries are descriptive and do not establish causes.",
            "Cluster profile: " + cluster_text,
        ])
        page("Clusters and association rules", [
            f"Cluster membership is available for every country-year row in clusters.csv. The cluster plot projects standardized six-component inputs to two principal components solely for display; clustering itself uses all six standardized components.",
            f"The leading rule is {r['top_rule']} → happiness_score=high, with lift {r['top_rule_lift']:.2f} and confidence {r['top_rule_confidence']:.1%}. Lift above one means the consequent is more common within the antecedent than in the full dataset.",
            "Inspect association_rules.csv for all tercile rules and pattern_analysis.csv for regional/year means, correlations, descriptive standardized coefficients, and score extremes.",
            rules_text,
        ], "cluster_plot.png")
        page("Patterns and interpretation", [
            f"Among observations in the high GDP tercile, mean happiness was {r['mean_score_high_gdp']:.3f}, compared with {r['mean_score_low_gdp']:.3f} for the low GDP tercile (Welch p={r['gdp_high_low_p']:.3g}). For social support, the corresponding means were {r['mean_score_high_social_support']:.3f} and {r['mean_score_low_social_support']:.3f} (p={r['social_support_high_low_p']:.3g}).",
            f"For life expectancy, high- and low-tercile mean scores were {r['mean_score_high_life_expectancy']:.3f} and {r['mean_score_low_life_expectancy']:.3f} (Welch p={r['life_expectancy_high_low_p']:.3g}). Such broad gradients may reflect overlapping national conditions and shared measurement structure.",
            f"In the {r['years_paired_n']} countries observed in both endpoint years, mean score was {r['mean_score_2015_paired']:.3f} in 2015 and {r['mean_score_2019_paired']:.3f} in 2019. The endpoint comparison is not a causal or individual-level trend.",
            regions_text,
        ], "heatmap.png")
        page("Limitations and files", [
            "Countries are not a random sample of people; national averages hide within-country variation. Cross-year definitions and coverage may shift, and the reported score components are correlated. Region values for 2017–2019 are carried forward from the 2015–2016 labels when country names match; countries without a source region remain Unknown.",
            "Files: cleaned_data.csv (harmonized country-year table and one-hot region fields); clusters.csv (assignments); association_rules.csv (tercile association measures); pattern_analysis.csv (summary patterns); scatter_plot.png, heatmap.png, cluster_plot.png; results.json (data-derived values); analysis.py (reproducible generation script).",
            "All figures and tables are generated locally from the supplied CSVs. Reproduce the analysis by running python analysis.py in a directory containing 2015.csv through 2019.csv.",
        ])


if __name__ == "__main__":
    main()
