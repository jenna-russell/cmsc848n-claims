"""Fit and evaluate SVR models for the 12-input, 500-output data."""

import json
import random
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


SEED = 0
ROOT = Path(__file__).resolve().parent


def load_numeric_csv(path):
    # First try the entire file as headerless numeric data. If that fails, the
    # first row is a header and pandas should infer it.
    try:
        values = pd.read_csv(path, header=None).apply(
            pd.to_numeric, errors="raise"
        ).to_numpy(dtype=float)
    except (ValueError, TypeError):
        values = pd.read_csv(path).apply(
            pd.to_numeric, errors="raise"
        ).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name} contains missing or non-finite values")
    return values


def make_svr():
    return make_pipeline(
        StandardScaler(),
        MultiOutputRegressor(SVR(kernel="rbf", C=10.0, epsilon=0.01, gamma="scale"), n_jobs=-1),
    )


def paired_p_less(a, b):
    """One-sided paired Wilcoxon p-value for whether a is lower than b."""
    delta = np.asarray(a) - np.asarray(b)
    if np.allclose(delta, 0):
        return 1.0
    return float(wilcoxon(a, b, alternative="less", zero_method="zsplit").pvalue)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    X = load_numeric_csv(ROOT / "12_Input.csv")
    Y = load_numeric_csv(ROOT / "a_full.csv")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"Input/output sample count mismatch: {X.shape[0]} vs {Y.shape[0]}")
    if X.shape != (500, 12) or Y.shape != (500, 500):
        print(f"Loaded {X.shape[0]} samples, {X.shape[1]} features, {Y.shape[1]} outputs")

    indices = np.arange(X.shape[0])
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=SEED)
    X_train, X_test = X[train_idx], X[test_idx]
    Y_train, Y_test = Y[train_idx], Y[test_idx]

    # Validation models are evaluated on the same held-out samples.
    validation_model = make_svr()
    validation_model.fit(X_train, Y_train)
    pred = validation_model.predict(X_test)

    dummy = DummyRegressor(strategy="mean")
    dummy.fit(X_train, Y_train)
    dummy_pred = dummy.predict(X_test)

    # Ridge provides a second multi-output regression benchmark.
    from sklearn.linear_model import Ridge
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X_train, Y_train)
    ridge_pred = ridge.predict(X_test)

    svr_mae_by_output = np.mean(np.abs(pred - Y_test), axis=0)
    dummy_mae_by_output = np.mean(np.abs(dummy_pred - Y_test), axis=0)
    ridge_mae_by_output = np.mean(np.abs(ridge_pred - Y_test), axis=0)
    svr_rmse_by_output = np.sqrt(np.mean((pred - Y_test) ** 2, axis=0))
    dummy_rmse_by_output = np.sqrt(np.mean((dummy_pred - Y_test) ** 2, axis=0))
    ridge_rmse_by_output = np.sqrt(np.mean((ridge_pred - Y_test) ** 2, axis=0))
    svr_r2_by_output = np.array([r2_score(Y_test[:, j], pred[:, j]) for j in range(Y.shape[1])])
    dummy_r2_by_output = np.array([r2_score(Y_test[:, j], dummy_pred[:, j]) for j in range(Y.shape[1])])
    ridge_r2_by_output = np.array([r2_score(Y_test[:, j], ridge_pred[:, j]) for j in range(Y.shape[1])])

    mae_p = paired_p_less(svr_mae_by_output, dummy_mae_by_output)
    rmse_p = paired_p_less(svr_rmse_by_output, dummy_rmse_by_output)
    ridge_mae_p = paired_p_less(svr_mae_by_output, ridge_mae_by_output)
    results = {
        "n_samples": int(X.shape[0]),
        "n_input_features": int(X.shape[1]),
        "n_output_dimensions": int(Y.shape[1]),
        "n_test_samples": int(len(test_idx)),
        "selected_sample_index": int(test_idx[0]),
        "svr_test_mean_r2": float(np.mean(svr_r2_by_output)),
        "svr_test_median_r2": float(np.median(svr_r2_by_output)),
        "svr_test_mean_mae": float(np.mean(svr_mae_by_output)),
        "dummy_test_mean_mae": float(np.mean(dummy_mae_by_output)),
        "svr_test_mean_rmse": float(np.mean(svr_rmse_by_output)),
        "dummy_test_mean_rmse": float(np.mean(dummy_rmse_by_output)),
        "ridge_test_mean_mae": float(np.mean(ridge_mae_by_output)),
        "ridge_test_mean_rmse": float(np.mean(ridge_rmse_by_output)),
        "lowest_mae_model": str(min(
            [("SVR", float(np.mean(svr_mae_by_output))),
             ("mean baseline", float(np.mean(dummy_mae_by_output))),
             ("Ridge", float(np.mean(ridge_mae_by_output)))],
            key=lambda item: item[1],
        )[0]),
        "svr_vs_dummy_mae_p": float(mae_p),
        "svr_vs_dummy_rmse_p": float(rmse_p),
        "svr_vs_ridge_mae_p": float(ridge_mae_p),
        "svr_positive_r2_outputs": int(np.sum(svr_r2_by_output > 0)),
        "ridge_positive_r2_outputs": int(np.sum(ridge_r2_by_output > 0)),
        "svr_lower_mae_outputs_than_dummy": int(np.sum(svr_mae_by_output < dummy_mae_by_output)),
        "svr_lower_rmse_outputs_than_dummy": int(np.sum(svr_rmse_by_output < dummy_rmse_by_output)),
    }

    # Plot the held-out observations for one complete 500-value output column.
    selected_position = 0
    selected_sample = int(test_idx[selected_position])
    actual_column = Y_test[selected_position, :]
    predicted_column = pred[selected_position, :]
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.scatter(actual_column, predicted_column, s=16, alpha=0.65, edgecolors="none")
    low = float(min(actual_column.min(), predicted_column.min()))
    high = float(max(actual_column.max(), predicted_column.max()))
    ax.plot([low, high], [low, high], color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="Actual output value", ylabel="SVR predicted output value",
           title=f"Held-out prediction accuracy: input row {selected_sample}")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(ROOT / "prediction_accuracy.png", dpi=160)
    plt.close(fig)

    # Print all 500 predicted output values for the selected input row.
    print(f"SVR prediction for input row {selected_sample} (500 output values):")
    print(np.array2string(predicted_column.reshape(-1, 1), threshold=np.inf, max_line_width=120))

    # The persisted model is fitted on all known pairs for downstream prediction.
    final_model = make_svr()
    final_model.fit(X, Y)
    joblib.dump(final_model, ROOT / "model.pkl")
    with (ROOT / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
