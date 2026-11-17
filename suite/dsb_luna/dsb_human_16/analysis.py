"""Load, cluster, summarize, and visualize data.csv deterministically."""

import colorsys
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


def load_data(path="data.csv"):
    df = pd.read_csv(path)
    if "target" not in df.columns:
        raise ValueError("data.csv must contain a 'target' column")
    X = df.drop(columns="target").to_numpy(dtype=float)
    y = df["target"].to_numpy()
    if X.ndim != 2 or X.shape[1] < 2:
        raise ValueError("data.csv must have at least two feature columns")
    if not np.isfinite(X).all():
        raise ValueError("Feature data must be finite")
    return df, X, y


def select_clusters(X):
    # Choose the component count with the lowest BIC over a small, reproducible
    # range. The selected model is then refit and its labels are made canonical.
    max_k = min(8, len(X))
    models = []
    for k in range(1, max_k + 1):
        model = GaussianMixture(
            n_components=k, covariance_type="full", n_init=5,
            random_state=0, reg_covar=1e-6,
        ).fit(X)
        models.append((model.bic(X), k, model))
    _, _, model = min(models, key=lambda item: (item[0], item[1]))
    labels = model.predict(X)
    centers = model.means_
    # Canonical labels: ascending center x, then center y for ties.
    order = sorted(range(model.n_components), key=lambda i: (centers[i, 0], centers[i, 1]))
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[int(label)] for label in labels], dtype=int)
    return labels


def main():
    out = Path(".")
    df, X, y = load_data()
    np.save(out / "X.npy", X)
    np.save(out / "y.npy", y)

    labels = select_clusters(X)
    pd.DataFrame({"cluster": labels}).to_csv(out / "clusters.csv", index=False)

    cluster_ids, counts = np.unique(labels, return_counts=True)
    n_clusters = int(len(cluster_ids))
    sizes = {int(k): int(v) for k, v in zip(cluster_ids, counts)}
    # Hue identifies the cluster; lightness decreases as the cluster grows.
    rank_order = sorted(cluster_ids, key=lambda k: (sizes[int(k)], -int(k)))
    lightness = {}
    if n_clusters == 1:
        lightness[int(rank_order[0])] = 0.42
    else:
        for rank, cluster_id in enumerate(rank_order):
            lightness[int(cluster_id)] = 0.76 - 0.40 * rank / (n_clusters - 1)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=160)
    for cluster_id in cluster_ids:
        hue = (0.02 + 0.61803398875 * int(cluster_id)) % 1.0
        rgb = colorsys.hls_to_rgb(hue, lightness[int(cluster_id)], 0.88)
        mask = labels == cluster_id
        ax.scatter(X[mask, 0], X[mask, 1], s=24, color=rgb,
                   label=f"Cluster {int(cluster_id)} (n={sizes[int(cluster_id)]})",
                   linewidths=0)
    ax.set_xlabel(str(df.columns[0]))
    ax.set_ylabel(str(df.columns[1]))
    ax.set_title("Clustering result")
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "clustering_result.png", bbox_inches="tight")
    plt.close(fig)

    results = {
        "n_points": int(len(X)),
        "n_features": int(X.shape[1]),
        "n_clusters": n_clusters,
    }
    for column_i in range(2):
        for class_id in sorted(pd.unique(y), key=lambda v: str(v)):
            results[f"target_{class_id}_mean_feature_{column_i + 1}"] = float(
                np.mean(X[y == class_id, column_i])
            )
    for cluster_id in cluster_ids:
        results[f"cluster_{int(cluster_id)}_n"] = int(sizes[int(cluster_id)])
    largest = max(cluster_ids, key=lambda k: (sizes[int(k)], -int(k)))
    results["largest_cluster_label"] = int(largest)
    results["largest_cluster_size"] = int(sizes[int(largest)])
    with (out / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
