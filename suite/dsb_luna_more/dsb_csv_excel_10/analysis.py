"""Train and evaluate a reproducible multi-output neural network regressor."""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib


SEED = 0
TEST_SIZE = 0.20


def load_numeric_csv(path: Path) -> np.ndarray:
    """Read a numeric table, accommodating exported column-label rows."""
    frame = pd.read_csv(path, header=0)
    values = frame.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"{path.name} must contain a finite numeric matrix")
    return values


def align_outputs(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Orient y so its rows correspond to the samples in x."""
    n_samples = x.shape[0]
    if y.shape[0] == n_samples:
        return y
    if y.shape[1] == n_samples:
        return y.T
    raise ValueError(
        f"Cannot align input shape {x.shape} and output shape {y.shape}: "
        "neither output axis matches the number of input rows"
    )


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    here = Path(__file__).resolve().parent

    x = load_numeric_csv(here / "input_data.csv")
    y_raw = load_numeric_csv(here / "output_data.csv")
    if x.ndim != 2 or x.shape[0] < 5 or x.shape[1] < 1:
        raise ValueError("Input data must have at least five rows and one feature")
    y = align_outputs(x, y_raw)

    row_ids = np.arange(x.shape[0])
    train_ids, test_ids = train_test_split(
        row_ids, test_size=TEST_SIZE, random_state=SEED, shuffle=True
    )
    x_train, x_test = x[train_ids], x[test_ids]
    y_train, y_test = y[train_ids], y[test_ids]

    # Scale features before fitting a regularized MLP. The held-out metrics are
    # calculated before refitting a final deployment model on all available rows.
    evaluation_model = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.01,
            learning_rate_init=0.001,
            max_iter=600,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=SEED,
        ),
    )
    evaluation_model.fit(x_train, y_train)
    y_pred = evaluation_model.predict(x_test)
    baseline_pred = np.broadcast_to(y_train.mean(axis=0), y_test.shape)

    nn_mae = float(mean_absolute_error(y_test, y_pred))
    baseline_mae = float(mean_absolute_error(y_test, baseline_pred))
    nn_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_pred)))
    nn_r2 = float(r2_score(y_test, y_pred, multioutput="uniform_average"))
    baseline_r2 = float(r2_score(y_test, baseline_pred, multioutput="uniform_average"))
    paired_p = float(
        ttest_rel(
            np.abs(y_test - baseline_pred).mean(axis=1),
            np.abs(y_test - y_pred).mean(axis=1),
            alternative="less",
        ).pvalue
    )

    per_output = []
    for j in range(y.shape[1]):
        per_output.append(
            {
                "output": f"output_{j}",
                "test_rows": int(len(test_ids)),
                "neural_net_mae": float(mean_absolute_error(y_test[:, j], y_pred[:, j])),
                "baseline_mae": float(mean_absolute_error(y_test[:, j], baseline_pred[:, j])),
                "neural_net_rmse": float(np.sqrt(mean_squared_error(y_test[:, j], y_pred[:, j]))),
                "baseline_rmse": float(np.sqrt(mean_squared_error(y_test[:, j], baseline_pred[:, j]))),
                "neural_net_r2": float(r2_score(y_test[:, j], y_pred[:, j])),
                "baseline_r2": float(r2_score(y_test[:, j], baseline_pred[:, j])),
            }
        )
    pd.DataFrame(per_output).to_csv(here / "evaluation_results.csv", index=False)

    # Refit on every aligned pair and persist both the estimator and mapping metadata.
    final_model = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.01,
            learning_rate_init=0.001,
            max_iter=600,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=SEED,
        ),
    )
    final_model.fit(x, y)
    joblib.dump(
        {
            "model": final_model,
            "input_features": int(x.shape[1]),
            "output_features": int(y.shape[1]),
            "input_shape": [int(v) for v in x.shape],
            "aligned_output_shape": [int(v) for v in y.shape],
            "output_names": [f"output_{j}" for j in range(y.shape[1])],
            "random_state": SEED,
        },
        here / "model.pkl",
    )

    best_row = max(per_output, key=lambda row: row["neural_net_r2"])
    results = {
        "n_samples": int(x.shape[0]),
        "n_input_features": int(x.shape[1]),
        "n_output_features": int(y.shape[1]),
        "n_train_samples": int(len(train_ids)),
        "n_test_samples": int(len(test_ids)),
        "neural_net_test_mae": nn_mae,
        "baseline_test_mae": baseline_mae,
        "neural_net_test_rmse": nn_rmse,
        "baseline_test_rmse": baseline_rmse,
        "neural_net_test_r2": nn_r2,
        "baseline_test_r2": baseline_r2,
        "baseline_vs_neural_abs_error_p": paired_p,
        "best_nn_r2_output": str(best_row["output"]),
        "best_nn_r2_value": float(best_row["neural_net_r2"]),
    }
    with (here / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
