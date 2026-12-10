"""Run the penguin PCA, visualization, and sex-classification analysis."""

import json
import os
import random

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_penguin")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_SEED = 0
FEATURES = [
    "culmen_length_mm",
    "culmen_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
]


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    raw = pd.read_csv("data.csv")
    missing_columns = [column for column in FEATURES + ["sex"] if column not in raw]
    if missing_columns:
        raise ValueError(f"data.csv is missing required columns: {missing_columns}")

    numeric = raw[FEATURES].apply(pd.to_numeric, errors="coerce")
    has_measurement = numeric.notna().any(axis=1)
    numeric = numeric.loc[has_measurement].copy()
    if len(numeric) < 2:
        raise ValueError("At least two rows with numeric measurements are required for PCA.")

    # Median imputation keeps partially observed records while safely handling
    # an entirely empty measurement column.
    medians = numeric.median(axis=0).fillna(0.0)
    imputed = numeric.fillna(medians)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputed)
    pca = PCA(n_components=min(len(FEATURES), len(imputed)), random_state=RANDOM_SEED)
    components = pca.fit_transform(scaled)

    sex = raw.loc[has_measurement, "sex"].astype("string").str.strip().str.upper()
    sex = sex.where(sex.isin(["MALE", "FEMALE"]), "")
    pca_frame = pd.DataFrame(
        components,
        columns=[f"PC{i + 1}" for i in range(components.shape[1])],
    )
    pca_frame.insert(0, "sample_id", numeric.index.to_numpy() + 1)
    pca_frame.insert(1, "sex", sex.fillna("").to_numpy())
    # Ratios are repeated on each observation so every CSV row carries the
    # variance metadata needed to interpret its component scores.
    for i, ratio in enumerate(pca.explained_variance_ratio_, start=1):
        pca_frame[f"explained_variance_ratio_PC{i}"] = float(ratio)
    pca_frame.to_csv("pca_results.csv", index=False, float_format="%.10g")

    if components.shape[1] < 2:
        raise ValueError("At least two PCA components are required for the 2D visualization.")
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    colors = {"FEMALE": "#d95f8d", "MALE": "#277da1"}
    for label in ["FEMALE", "MALE"]:
        selected = sex.to_numpy() == label
        ax.scatter(
            components[selected, 0],
            components[selected, 1],
            label=label.title(),
            color=colors[label],
            alpha=0.75,
            edgecolors="white",
            linewidths=0.35,
            s=38,
        )
    unlabeled = ~sex.isin(["FEMALE", "MALE"]).to_numpy()
    if unlabeled.any():
        ax.scatter(
            components[unlabeled, 0],
            components[unlabeled, 1],
            label="Unknown sex",
            color="#9a9a9a",
            alpha=0.6,
            s=32,
        )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
    ax.set_title("Penguin measurements projected onto the first two PCs")
    ax.axhline(0, color="#d0d0d0", linewidth=0.7, zorder=0)
    ax.axvline(0, color="#d0d0d0", linewidth=0.7, zorder=0)
    ax.legend(frameon=False)
    ax.grid(alpha=0.16)
    fig.savefig("pca_visualization.png", dpi=160)
    plt.close(fig)

    labeled = sex.isin(["MALE", "FEMALE"]).to_numpy()
    y = sex.to_numpy()[labeled]
    if len(np.unique(y)) != 2 or min(np.unique(y, return_counts=True)[1]) < 2:
        raise ValueError("At least two labeled examples of each sex are required for classification.")
    reduced_features = pca_frame.loc[labeled, [f"PC{i + 1}" for i in range(components.shape[1])]].to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(
        reduced_features,
        y,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    classifier = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    classifier.fit(x_train, y_train)
    accuracy = float(accuracy_score(y_test, classifier.predict(x_test)))
    with open("model_accuracy.txt", "w", encoding="utf-8") as output:
        output.write(f"Held-out accuracy: {accuracy:.6f}\n")
        output.write(f"Train/test split: {len(y_train)}/{len(y_test)} (test_size=0.2, random_state={RANDOM_SEED})\n")
        output.write("Classifier: LogisticRegression on PCA component scores\n")

    # Group comparisons use observed values for each individual feature.
    original_for_comparison = raw.loc[has_measurement, FEATURES].apply(pd.to_numeric, errors="coerce")
    valid_sex = sex.isin(["MALE", "FEMALE"]).to_numpy()
    group_stats = {}
    for feature in FEATURES:
        male = original_for_comparison.loc[valid_sex & (sex.to_numpy() == "MALE"), feature].dropna()
        female = original_for_comparison.loc[valid_sex & (sex.to_numpy() == "FEMALE"), feature].dropna()
        group_stats[feature] = {
            "male": float(male.mean()),
            "female": float(female.mean()),
            "p": float(ttest_ind(male, female, equal_var=False).pvalue),
        }

    means_by_sex = {
        label: float(original_for_comparison.loc[sex.to_numpy() == label, "body_mass_g"].mean())
        for label in ["MALE", "FEMALE"]
    }
    results = {
        "n_pca_rows": int(len(pca_frame)),
        "n_labeled_penguins": int(labeled.sum()),
        "n_male": int(np.sum(y == "MALE")),
        "n_female": int(np.sum(y == "FEMALE")),
        "n_visualized_components": int(2),
        "model_accuracy": float(accuracy),
        "pca_pc1_variance_ratio": float(pca.explained_variance_ratio_[0]),
        "pca_pc2_variance_ratio": float(pca.explained_variance_ratio_[1]),
        "pca_first_two_variance_pct": float(100 * pca.explained_variance_ratio_[:2].sum()),
        "mean_culmen_length_male_mm": group_stats["culmen_length_mm"]["male"],
        "mean_culmen_length_female_mm": group_stats["culmen_length_mm"]["female"],
        "culmen_length_welch_p": group_stats["culmen_length_mm"]["p"],
        "mean_culmen_depth_male_mm": group_stats["culmen_depth_mm"]["male"],
        "mean_culmen_depth_female_mm": group_stats["culmen_depth_mm"]["female"],
        "culmen_depth_welch_p": group_stats["culmen_depth_mm"]["p"],
        "mean_flipper_length_male_mm": group_stats["flipper_length_mm"]["male"],
        "mean_flipper_length_female_mm": group_stats["flipper_length_mm"]["female"],
        "flipper_length_welch_p": group_stats["flipper_length_mm"]["p"],
        "mean_body_mass_male_g": means_by_sex["MALE"],
        "mean_body_mass_female_g": means_by_sex["FEMALE"],
        "body_mass_welch_p": group_stats["body_mass_g"]["p"],
        "highest_mean_body_mass_sex": str(max(means_by_sex, key=means_by_sex.get)),
    }
    with open("results.json", "w", encoding="utf-8") as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
