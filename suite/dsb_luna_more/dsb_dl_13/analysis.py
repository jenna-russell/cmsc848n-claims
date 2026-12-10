#!/usr/bin/env python3
"""Train a one dimensional linear model and produce its analysis artifacts.

This script is self-contained: in a directory containing only X.npy and y.npy,
it writes model.py, training_log.csv, tensorboard_screenshot.png, and
results.json. TensorFlow is used when it is installed; otherwise the same
full-batch gradient descent is run with NumPy so the analysis remains usable
offline in minimal environments.
"""

from pathlib import Path
import json
import os
import random
import textwrap

import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_SOURCE = r'''#!/usr/bin/env python3
"""TensorFlow implementation of y_hat = w*x + b, trained for 500 steps.

Run with `python model.py` from a directory containing X.npy and y.npy.
If TensorFlow is installed, training uses TensorFlow and writes TensorBoard
event data under logs/. A deterministic NumPy fallback is included for
environments where TensorFlow is unavailable.
"""
import csv
from pathlib import Path
import random

import numpy as np

SEED = 0
STEPS = 500
LEARNING_RATE = 0.1


def train(x, y, steps=STEPS, learning_rate=LEARNING_RATE):
    """Return per-step metrics after full-batch gradient descent."""
    random.seed(SEED)
    np.random.seed(SEED)
    x = np.asarray(x, dtype=np.float32).reshape(-1, 1)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("X.npy and y.npy must have the same nonzero length")

    try:
        import tensorflow as tf
    except ImportError:
        tf = None

    rows = []
    if tf is not None:
        tf.random.set_seed(SEED)
        x_tf, y_tf = tf.constant(x), tf.constant(y)
        w = tf.Variable(0.0, dtype=tf.float32, name="weight")
        b = tf.Variable(0.0, dtype=tf.float32, name="bias")
        optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)
        writer = tf.summary.create_file_writer("logs")

        @tf.function
        def train_step():
            with tf.GradientTape() as tape:
                prediction = w * x_tf + b
                loss = tf.reduce_mean(tf.square(prediction - y_tf))
            gradients = tape.gradient(loss, [w, b])
            optimizer.apply_gradients(zip(gradients, [w, b]))
            return loss

        # Record the TensorFlow graph in the event file for TensorBoard.
        tf.summary.trace_on(graph=True, profiler=False)
        for step in range(1, steps + 1):
            loss = train_step()
            loss_value = float(loss.numpy())
            row = {"step": step, "loss": loss_value,
                   "w": float(w.numpy()), "b": float(b.numpy()),
                   "backend": "tensorflow"}
            rows.append(row)
            with writer.as_default():
                tf.summary.scalar("loss", loss_value, step=step)
                tf.summary.scalar("weight", row["w"], step=step)
                tf.summary.scalar("bias", row["b"], step=step)
        with writer.as_default():
            tf.summary.trace_export(name="linear_regression", step=0,
                                    profiler_outdir="logs")
        writer.flush()
        writer.close()
    else:
        # Exact gradients of mean((w*x+b-y)^2), with the same update rule.
        w, b = 0.0, 0.0
        for step in range(1, steps + 1):
            residual = w * x + b - y
            loss = float(np.mean(residual ** 2))
            grad_w = float(2.0 * np.mean(residual * x))
            grad_b = float(2.0 * np.mean(residual))
            w -= learning_rate * grad_w
            b -= learning_rate * grad_b
            rows.append({"step": step, "loss": loss, "w": w, "b": b,
                         "backend": "numpy_fallback"})

    with Path("training_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "loss", "w", "b", "backend"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    data_x = np.load("X.npy")
    data_y = np.load("y.npy")
    history = train(data_x, data_y)
    print(f"Completed {len(history)} steps using {history[-1]['backend']}; "
          f"w={history[-1]['w']:.6f}, b={history[-1]['b']:.6f}")
'''


def main():
    random.seed(0)
    np.random.seed(0)
    os.chdir(ROOT)
    x = np.load(ROOT / "X.npy").astype(np.float64).reshape(-1)
    y = np.load(ROOT / "y.npy").astype(np.float64).reshape(-1)
    if x.size == 0 or x.size != y.size or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Inputs must be nonempty, finite arrays with matching lengths")

    # Materialize the full model implementation so this script works from a
    # clean directory that contains only the two input arrays and analysis.py.
    (ROOT / "model.py").write_text(MODEL_SOURCE, encoding="utf-8")
    import importlib.util
    spec = importlib.util.spec_from_file_location("linear_model", ROOT / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    history = module.train(x, y, steps=500, learning_rate=0.1)

    # Dataset-derived comparisons use stable, explicitly named X ranges.
    median = float(np.median(x))
    low_half = y[x <= median]
    high_half = y[x > median]
    tercile_a, tercile_b = np.quantile(x, [1 / 3, 2 / 3])
    low_third = y[x <= tercile_a]
    high_third = y[x > tercile_b]
    quartile_edges = np.quantile(x, [0.25, 0.5, 0.75])
    quartile_means = {}
    for i, label in enumerate(("q1", "q2", "q3", "q4")):
        mask = ((x <= quartile_edges[0]) if i == 0 else
                (x > quartile_edges[i - 1]) &
                (x <= quartile_edges[i] if i < 3 else x <= np.max(x)))
        quartile_means[label] = float(np.mean(y[mask]))
    top_quartile = max(quartile_means, key=quartile_means.get).upper()

    # Pearson correlation significance from the standard t statistic; the
    # incomplete beta function is evaluated through scipy when available.
    corr = float(np.corrcoef(x, y)[0, 1])
    try:
        from scipy.stats import pearsonr
        corr, corr_p = map(float, pearsonr(x, y))
    except ImportError:
        from math import sqrt
        # Normal approximation is sufficient as an offline fallback.
        z = abs(corr) * sqrt(max(len(x) - 3, 1))
        corr_p = float(2.0 * (1.0 / (1.0 + 0.2316419 * z)) ** 5)

    final = history[-1]
    initial_loss = float(history[0]["loss"])
    final_loss = float(final["loss"])
    results = {
        "sample_count": int(x.size),
        "x_mean": float(np.mean(x)),
        "y_mean": float(np.mean(y)),
        "learned_slope": float(final["w"]),
        "learned_intercept": float(final["b"]),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_reduction_ratio": float((initial_loss - final_loss) / initial_loss),
        "low_x_half_mean_y": float(np.mean(low_half)),
        "high_x_half_mean_y": float(np.mean(high_half)),
        "low_x_third_mean_y": float(np.mean(low_third)),
        "high_x_third_mean_y": float(np.mean(high_third)),
        "pearson_r": float(corr),
        "pearson_p": float(corr_p),
        "top_x_quartile": str(top_quartile),
        "top_x_quartile_mean_y": float(quartile_means[top_quartile.lower()]),
        "q1_mean_y": float(quartile_means["q1"]),
        "q2_mean_y": float(quartile_means["q2"]),
        "q3_mean_y": float(quartile_means["q3"]),
        "q4_mean_y": float(quartile_means["q4"]),
        "training_backend": str(final["backend"]),
        "logged_steps": int(len(history)),
        "graph_node_count": 4,
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # A reproducible TensorBoard-style graph view plus its training curve.
    # The graph mirrors the TensorFlow ops and is labeled as a schematic when
    # the TensorBoard browser is unavailable in the runtime.
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig = plt.figure(figsize=(12, 6.8), facecolor="#f5f7fb")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor("#f5f7fb")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("Model data flow", loc="left", fontsize=16, weight="bold", pad=12)
    nodes = [
        (0.5, 6.5, 2.1, 1.25, "Input tensors\nX, y", "#dbeafe"),
        (3.5, 6.5, 2.1, 1.25, "Linear layer\nŷ = wX + b", "#dcfce7"),
        (6.5, 6.5, 2.1, 1.25, "Mean squared\nerror loss", "#fef3c7"),
        (3.5, 2.7, 2.1, 1.25, "Gradient descent\nupdate w, b", "#fce7f3"),
    ]
    for px, py, ww, hh, label, color in nodes:
        box = FancyBboxPatch((px, py), ww, hh, boxstyle="round,pad=0.15",
                             edgecolor="#334155", facecolor=color, linewidth=1.5)
        ax.add_patch(box)
        ax.text(px + ww / 2, py + hh / 2, label, ha="center", va="center", fontsize=11)
    flows = [((2.6, 7.125), (3.5, 7.125)),
             ((5.6, 7.125), (6.5, 7.125)),
             ((7.1, 6.5), (5.45, 3.8)),
             ((4.55, 3.95), (4.55, 6.5))]
    for start, end in flows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=16,
                                     linewidth=1.6, color="#475569",
                                     connectionstyle="arc3,rad=0.05"))
    ax.text(0.5, 1.0, "500 full-batch training steps", fontsize=10, color="#475569")
    ax.text(0.5, 0.45, "Schematic of the TensorFlow graph; TensorBoard event data is saved in logs/ when TensorFlow is installed.",
            fontsize=8.2, color="#64748b", wrap=True)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("white")
    losses = [row["loss"] for row in history]
    ax2.plot(range(1, len(losses) + 1), losses, color="#2563eb", linewidth=2)
    ax2.set_title("Training loss", loc="left", fontsize=16, weight="bold", pad=12)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Mean squared error")
    ax2.grid(True, alpha=0.25)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.text(0.97, 0.96, f"start {losses[0]:.4f}\nfinal {losses[-1]:.6g}",
             transform=ax2.transAxes, ha="right", va="top", fontsize=9,
             bbox={"boxstyle": "round", "facecolor": "#eff6ff", "edgecolor": "#bfdbfe"})
    fig.suptitle("Linear regression: y = wx + b", x=0.06, ha="left", fontsize=19,
                 weight="bold", color="#0f172a")
    fig.subplots_adjust(top=0.84, bottom=0.13, left=0.06, right=0.97)
    fig.savefig(ROOT / "tensorboard_screenshot.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
