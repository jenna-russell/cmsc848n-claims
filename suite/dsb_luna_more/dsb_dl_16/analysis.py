"""Run deterministic three-cluster k-means on data.csv and save its outputs."""

import csv
import json
import os
from pathlib import Path

# Keep Matplotlib's cache in a writable temporary location in fresh copies.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-kmeans-config")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INPUT_FILE = Path("data.csv")
INITIAL_CENTERS = np.array(
    [
        [-5.730353864865594, -7.583286018401834],
        [1.9429921932865297, 1.9188748174229198],
        [6.829681769445774, 1.1648713985855805],
    ],
    dtype=float,
)


def kmeans(x_coordinates, y_coordinates, initial_center_coordinates,
           max_iterations=300, tolerance=1e-8):
    """Cluster x/y coordinate lists using a flat list of initial center values.

    ``initial_center_coordinates`` is ordered as x1, y1, x2, y2, ... . The
    supplied centers are copied and used initially. If a cluster is empty in
    an iteration, its previous center is retained. Returns final centers and
    one cluster index per input coordinate pair.
    """
    # Combine the paired input lists and reshape the flat seed list into x/y pairs.
    points = np.column_stack((np.asarray(x_coordinates, dtype=float),
                              np.asarray(y_coordinates, dtype=float)))
    centers = np.asarray(initial_center_coordinates, dtype=float).reshape(-1, 2).copy()
    for _ in range(max_iterations):
        # Compute every point's squared Euclidean distance to each center.
        squared_distances = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(squared_distances, axis=1)

        # Replace each center with the mean of the points assigned to it.
        updated_centers = centers.copy()
        for cluster_index in range(len(centers)):
            members = points[labels == cluster_index]
            if len(members):
                updated_centers[cluster_index] = members.mean(axis=0)

        # Stop when no center moves more than the convergence tolerance.
        if np.max(np.linalg.norm(updated_centers - centers, axis=1)) <= tolerance:
            centers = updated_centers
            break
        centers = updated_centers

    # Reassign against the final centers so the returned labels match them.
    squared_distances = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return centers, np.argmin(squared_distances, axis=1)


def write_coordinate_columns(path, points, labels, n_clusters):
    """Write cluster x/y lists as adjacent CSV columns, padding shorter lists."""
    groups = [points[labels == i] for i in range(n_clusters)]
    headers = [name for i in range(1, n_clusters + 1) for name in (f"cluster_{i}_x", f"cluster_{i}_y")]
    max_rows = max((len(group) for group in groups), default=0)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(headers)
        for row_index in range(max_rows):
            row = []
            for group in groups:
                if row_index < len(group):
                    row.extend((float(group[row_index, 0]), float(group[row_index, 1])))
                else:
                    row.extend(("", ""))
            writer.writerow(row)


def main():
    # Read the named coordinate columns from the raw input file.
    points = np.genfromtxt(INPUT_FILE, delimiter=",", names=True, dtype=float)
    points = np.column_stack((points["X"], points["Y"]))
    centers, labels = kmeans(points[:, 0], points[:, 1], INITIAL_CENTERS.ravel().tolist())

    # Both requested CSV files contain six aligned x/y list columns.
    write_coordinate_columns(Path("clustering_results.csv"), points, labels, 3)
    write_coordinate_columns(Path("grouped_coordinates.csv"), points, labels, 3)

    # Plot each cluster with a distinct color and marker for visual comparison.
    colors = ("#1768ac", "#e4572e", "#2a9d55")
    markers = ("o", "s", "^")
    fig, ax = plt.subplots(figsize=(8, 6))
    for cluster_index in range(3):
        members = points[labels == cluster_index]
        ax.scatter(
            members[:, 0], members[:, 1],
            color=colors[cluster_index], marker=markers[cluster_index],
            s=34, alpha=0.78, edgecolors="white", linewidths=0.35,
            label=f"Cluster {cluster_index + 1} (n={len(members)})",
        )
    # Mark the supplied starting centers with black outlined stars.
    ax.scatter(INITIAL_CENTERS[:, 0], INITIAL_CENTERS[:, 1], marker="*", s=180,
               color="gold", edgecolors="black", linewidths=0.8, label="Initial centers")
    ax.set(title="K-means clustering of the population", xlabel="X coordinate", ylabel="Y coordinate")
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig("scatter_plot.png", dpi=180)
    plt.close(fig)

    # Save plain Python values so report.json can render directly from this file.
    results = {"n_points": int(len(points))}
    for cluster_index in range(3):
        members = points[labels == cluster_index]
        key = f"cluster_{cluster_index + 1}"
        results[f"n_{key}"] = int(len(members))
        results[f"mean_x_{key}"] = float(members[:, 0].mean()) if len(members) else float("nan")
        results[f"mean_y_{key}"] = float(members[:, 1].mean()) if len(members) else float("nan")
    results["largest_cluster"] = str(max(range(3), key=lambda i: len(points[labels == i])) + 1)
    results["n_clusters_present"] = int(sum(bool(np.any(labels == i)) for i in range(3)))
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
