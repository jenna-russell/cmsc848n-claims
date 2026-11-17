#!/usr/bin/env python3
"""Reproducible simple linear regression with gradient descent and report outputs."""
import csv
import json
import math
import os
import random
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / f"matplotlib-{os.getuid()}"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t
from matplotlib.backends.backend_pdf import PdfPages

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
INPUT = Path("data.csv")


def load_data(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        if len(names) < 2:
            raise ValueError("data.csv must contain at least two columns")
        # The first two columns are the predictor and response, independent of their labels.
        x_name, y_name = names[:2]
        x_values, y_values = [], []
        for row in reader:
            try:
                x, y = float(row[x_name]), float(row[y_name])
            except (TypeError, ValueError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                x_values.append(x)
                y_values.append(y)
    if len(x_values) < 3:
        raise ValueError("At least three finite numeric observations are required in the first two columns")
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if np.ptp(x) == 0:
        raise ValueError("The predictor must vary")
    return x_name, y_name, x, y


def fit_gradient_descent(x, y, learning_rate=0.01, iterations=2000):
    """Minimize J(w,b)=mean((wx+b-y)^2)/2 with simultaneous batch updates."""
    w, b = 0.0, 0.0
    losses = np.empty(iterations + 1, dtype=float)
    n = len(x)
    for i in range(iterations + 1):
        error = w * x + b - y
        losses[i] = float(np.mean(error ** 2) / 2.0)
        if i < iterations:
            dw = float(np.mean(error * x))
            db = float(np.mean(error))
            w -= learning_rate * dw
            b -= learning_rate * db
    return float(w), float(b), losses


def ols_slope_pvalue(x, y, slope, intercept):
    n = len(x)
    residuals = y - (slope * x + intercept)
    sse = float(np.sum(residuals ** 2))
    sxx = float(np.sum((x - np.mean(x)) ** 2))
    se = math.sqrt((sse / (n - 2)) / sxx) if sxx > 0 and n > 2 else math.inf
    if se == 0:
        return 0.0
    return float(2 * student_t.sf(abs(slope / se), df=n - 2))


def save_figures(x, y, x_name, y_name, w, b, losses, results):
    order = np.argsort(x)
    xx = x[order]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.scatter(x, y, s=28, alpha=.72, color="#2878B5", edgecolor="white", linewidth=.35, label="Observed data")
    ax.plot(xx, w * xx + b, color="#D1495B", linewidth=2.5, label="Gradient descent fit")
    ax.set(xlabel=x_name, ylabel=y_name, title="Simple linear regression fit")
    ax.grid(alpha=.22)
    ax.legend()
    fig.tight_layout()
    fig.savefig("training_results.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(np.arange(len(losses)), losses, color="#2878B5", linewidth=1.8)
    ax.set(xlabel="Iteration", ylabel="Cost J(w, b)", title="Gradient descent convergence")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig("cost_function_plot.png", dpi=170)
    plt.close(fig)

    # Center parameter grids on the converged solution and show matching surface/contours.
    w_span = max(abs(w) * .9, 1.0)
    b_span = max(float(np.std(y)) * 1.5, 1.0)
    wg = np.linspace(w - w_span, w + w_span, 75)
    bg = np.linspace(b - b_span, b + b_span, 75)
    W, B = np.meshgrid(wg, bg)
    J = np.mean((W[..., None] * x + B[..., None] - y) ** 2, axis=2) / 2.0
    fig = plt.figure(figsize=(13, 5.4))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    surf = ax3.plot_surface(W, B, J, cmap="viridis", linewidth=0, antialiased=True, alpha=.9)
    ax3.scatter([w], [b], [results["final_cost"]], color="red", s=35, label="Fitted parameters")
    ax3.set(xlabel="w (slope)", ylabel="b (intercept)", zlabel="Cost", title="Cost surface")
    ax3.legend(loc="upper left")
    fig.colorbar(surf, ax=ax3, shrink=.62, pad=.08, label="Cost")
    ax2 = fig.add_subplot(1, 2, 2)
    levels = np.geomspace(max(float(J.min()), 1e-5), float(J.max()), 24)
    contour = ax2.contourf(W, B, J, levels=levels, cmap="viridis")
    ax2.contour(W, B, J, levels=levels, colors="white", linewidths=.4, alpha=.7)
    ax2.scatter([w], [b], color="red", marker="*", s=120, label="Fitted parameters")
    ax2.set(xlabel="w (slope)", ylabel="b (intercept)", title="Cost contours")
    ax2.legend()
    fig.colorbar(contour, ax=ax2, label="Cost")
    fig.tight_layout()
    fig.savefig("3D_contour_plot.png", dpi=170)
    plt.close(fig)


def write_pdf(x_name, y_name, results, x, y, w, b, losses):
    with PdfPages("experimental_report.pdf") as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.subplots_adjust(left=.11, right=.91, top=.92, bottom=.08)
        body = (
            "Experimental Report: Simple Linear Regression by Gradient Descent\n\n"
            f"Dataset and processing. The input was data.csv. The first two columns, {x_name!r} and {y_name!r}, "
            "were used as the predictor and response. Rows with nonnumeric or nonfinite values in either column "
            "were omitted; no imputation, scaling, or random split was used. The resulting dataset contains "
            f"{results['n_observations']} paired observations. This is a one-predictor regression experiment, "
            "so all available valid pairs were used for fitting and descriptive evaluation.\n\n"
            "Gradient descent implementation. The model is y_hat = w*x + b and the objective is "
            "J(w,b) = (1/(2n))*sum((w*x_i+b-y_i)^2). Starting from w=b=0, each iteration computes the "
            "batch gradients dJ/dw = mean((y_hat-y)*x) and dJ/db = mean(y_hat-y), then updates both parameters "
            f"simultaneously with learning rate {results['learning_rate']:.4g}. The run performed "
            f"{results['iterations']} updates. The final fitted slope is {w:.6f} and the intercept is {b:.6f}, "
            f"giving y_hat = {w:.6f}*x + {b:.6f}.\n\n"
            "Regression results. The fit has mean squared error "
            f"{results['mse']:.6f}, R-squared {results['r_squared']:.6f}, and Pearson correlation "
            f"{results['pearson_r']:.6f}. The estimated slope is "
            f"{'positive' if w > 0 else 'negative' if w < 0 else 'zero'}, so the fitted response "
            f"{'increases' if w > 0 else 'decreases' if w < 0 else 'does not change'} by about "
            f"{abs(w):.4f} {y_name} units per one {x_name} unit. The OLS slope test gives "
            f"p={results['slope_p_value']:.6g} (two-sided; t reference with {results['slope_test_df']} degrees "
            "of freedom). The high-x half mean response is "
            f"{results['mean_y_upper_x_half']:.6f}; the low-x half mean response is "
            f"{results['mean_y_lower_x_half']:.6f}. These summaries describe association in this dataset and "
            "do not establish a causal effect.\n\n"
            "Visualization interpretation. training_results.png plots the observed pairs and fitted line, "
            "showing the direction and residual scatter around the estimated linear trend. cost_function_plot.png "
            "tracks the objective from initialization through the updates; a falling curve indicates progress "
            "toward a lower-cost fit. 3D_contour_plot.png shows the same objective across slope/intercept "
            "values as a surface and as level curves; the marked solution lies near the bottom of the convex "
            "quadratic surface. The contour plot makes the joint parameter tradeoff and location of the minimum "
            "easier to inspect.\n\n"
            f"Convergence check: initial cost {results['initial_cost']:.6f}; final cost "
            f"{results['final_cost']:.6f}. The cost reduction is "
            f"{results['cost_reduction_fraction']:.6%}."
        )
        fig.text(.5, .96, "Experimental Report", ha="center", va="top", fontsize=18, weight="bold")
        fig.text(.5, .925, "Simple linear regression solved with batch gradient descent", ha="center", va="top", fontsize=10)
        fig.text(.1, .89, body, ha="left", va="top", fontsize=10.2, linespacing=1.38, wrap=True)
        pdf.savefig(fig)
        plt.close(fig)
        # A visual appendix places each generated plot on its own readable page.
        for filename, title in [("training_results.png", "Training data and fitted regression"),
                                ("cost_function_plot.png", "Cost by iteration"),
                                ("3D_contour_plot.png", "Parameter cost surface and contours")]:
            image = plt.imread(filename)
            fig, ax = plt.subplots(figsize=(8.27, 6.2))
            ax.imshow(image)
            ax.axis("off")
            fig.suptitle(title, fontsize=14)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def main():
    x_name, y_name, x, y = load_data(INPUT)
    learning_rate, iterations = 0.01, 2000
    w, b, losses = fit_gradient_descent(x, y, learning_rate, iterations)
    pred = w * x + b
    residual = y - pred
    sse = float(np.sum(residual ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    median = float(np.median(x))
    lower = y[x <= median]
    upper = y[x > median]
    edges = np.quantile(x, [0, 1/3, 2/3, 1])
    labels = np.digitize(x, edges[1:-1], right=True)
    tercile_means = [float(np.mean(y[labels == k])) for k in range(3)]
    tercile_names = ["lower", "middle", "upper"]
    top_tercile = tercile_names[int(np.argmax(tercile_means))]
    final_cost = float(losses[-1])
    initial_cost = float(losses[0])
    results = {
        "n_observations": int(len(x)),
        "predictor_name": str(x_name),
        "response_name": str(y_name),
        "learning_rate": float(learning_rate),
        "iterations": int(iterations),
        "slope": float(w),
        "intercept": float(b),
        "mse": float(np.mean(residual ** 2)),
        "r_squared": float(1.0 - sse / sst),
        "pearson_r": float(np.corrcoef(x, y)[0, 1]),
        "slope_p_value": float(ols_slope_pvalue(x, y, w, b)),
        "significance_level": float(0.05),
        "slope_test_df": int(len(x) - 2),
        "mean_y_lower_x_half": float(np.mean(lower)),
        "mean_y_upper_x_half": float(np.mean(upper)),
        "mean_y_lower_x_tercile": float(tercile_means[0]),
        "mean_y_middle_x_tercile": float(tercile_means[1]),
        "mean_y_upper_x_tercile": float(tercile_means[2]),
        "top_x_tercile": str(top_tercile),
        "initial_cost": float(initial_cost),
        "final_cost": float(final_cost),
        "cost_reduction_fraction": float((initial_cost - final_cost) / initial_cost),
    }
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
    save_figures(x, y, x_name, y_name, w, b, losses, results)
    write_pdf(x_name, y_name, results, x, y, w, b, losses)
    # Keep the requested standalone implementation alongside this full reproducible driver.
    code_output = Path("linear_regression_code.py").resolve()
    if Path(__file__).resolve() != code_output:
        shutil.copyfile(Path(__file__).resolve(), code_output)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
