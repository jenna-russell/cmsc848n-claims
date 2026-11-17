"""SSA-BP regression analysis for data.xlsx.

The script uses a seeded train/test split, optimizes a one-hidden-layer neural
network with a Sparrow Search Algorithm, fine-tunes the best candidate by BP,
and writes model parameters and holdout metrics.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, ttest_rel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


SEED = 0
HIDDEN_UNITS = 12
POPULATION = 36
ITERATIONS = 120
BP_EPOCHS = 700


def unpack(theta: np.ndarray, n_features: int, n_hidden: int):
    """Convert flat vectors (or a population matrix) to network arrays."""
    n_w1 = n_features * n_hidden
    n_b1 = n_hidden
    n_w2 = n_hidden
    w1 = theta[..., :n_w1].reshape(theta.shape[:-1] + (n_features, n_hidden))
    b1 = theta[..., n_w1:n_w1 + n_b1]
    w2 = theta[..., n_w1 + n_b1:n_w1 + n_b1 + n_hidden]
    b2 = theta[..., -1]
    return w1, b1, w2, b2


def predict_population(theta: np.ndarray, x: np.ndarray, n_hidden: int):
    w1, b1, w2, b2 = unpack(theta, x.shape[1], n_hidden)
    hidden = np.tanh(np.einsum("nd,pdh->pnh", x, w1) + b1[:, None, :])
    return np.einsum("pnh,ph->pn", hidden, w2) + b2[:, None]


def fitness_population(theta: np.ndarray, x: np.ndarray, y: np.ndarray, n_hidden: int):
    pred = predict_population(theta, x, n_hidden)
    return np.mean((pred - y[None, :]) ** 2, axis=1)


def sparrow_search(x: np.ndarray, y: np.ndarray, n_hidden: int, rng: np.random.Generator):
    """Minimize training MSE with producer, scrounger, and scout updates."""
    dim = x.shape[1] * n_hidden + 2 * n_hidden + 1
    lower, upper = -2.5, 2.5
    # Small initial weights keep tanh units in their responsive range.
    pop = np.clip(rng.normal(0.0, 0.45, size=(POPULATION, dim)), lower, upper)
    scores = fitness_population(pop, x, y, n_hidden)
    best_idx = int(np.argmin(scores))
    best, best_score = pop[best_idx].copy(), float(scores[best_idx])
    n_producers = max(2, int(0.20 * POPULATION))
    n_scouts = max(2, int(0.10 * POPULATION))

    for step in range(ITERATIONS):
        order = np.argsort(scores)
        pop, scores = pop[order], scores[order]
        current_best, current_worst = pop[0].copy(), pop[-1].copy()
        threshold = rng.random()
        # Producers search broadly early and contract as the run proceeds.
        for i in range(n_producers):
            if threshold < 0.8:
                decay = math.exp(-(i + 1) / (rng.random() * ITERATIONS + 1e-12))
                pop[i] *= decay
            else:
                pop[i] += rng.normal(0, 0.08, dim)
        # Scroungers follow good candidates or disperse from the worst one.
        for i in range(n_producers, POPULATION):
            if i > POPULATION // 2:
                direction = rng.choice((-1.0, 1.0), size=dim)
                pop[i] = current_worst + direction * np.abs(pop[i] - current_worst) / (i + 1)
            else:
                pop[i] = current_best + rng.normal(0, 0.12, dim) * np.abs(pop[i] - current_best)
        # Scouts respond to danger by moving around the current best or away
        # from their current position, as in the standard SSA update.
        scout_ids = rng.choice(POPULATION, size=n_scouts, replace=False)
        for i in scout_ids:
            if scores[i] > scores[0]:
                pop[i] = current_best + rng.normal(0, 0.15, dim) * np.abs(pop[i] - current_best)
            else:
                pop[i] += rng.normal(0, 0.25, dim) * (pop[i] - current_worst) / (abs(scores[i] - scores[-1]) + 1e-8)
        pop = np.clip(pop, lower, upper)
        scores = fitness_population(pop, x, y, n_hidden)
        idx = int(np.argmin(scores))
        if scores[idx] < best_score:
            best, best_score = pop[idx].copy(), float(scores[idx])

    return best


def bp_fine_tune(theta: np.ndarray, x: np.ndarray, y: np.ndarray, n_hidden: int):
    """Adam backpropagation from the SSA solution; full-batch deterministic."""
    w1, b1, w2, b2 = (a.copy() for a in unpack(theta, x.shape[1], n_hidden))
    params = [w1, b1, w2, np.asarray(b2).reshape(1)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr, beta1, beta2, eps = 0.008, 0.9, 0.999, 1e-8
    n = len(y)
    for t in range(1, BP_EPOCHS + 1):
        hidden = np.tanh(x @ params[0] + params[1])
        pred = hidden @ params[2] + params[3][0]
        dz2 = 2.0 * (pred - y) / n
        grad_w2 = hidden.T @ dz2
        grad_b2 = np.asarray([dz2.sum()])
        dz1 = (dz2[:, None] * params[2][None, :]) * (1.0 - hidden**2)
        grads = [x.T @ dz1, dz1.sum(axis=0), grad_w2, grad_b2]
        for j, grad in enumerate(grads):
            m[j] = beta1 * m[j] + (1 - beta1) * grad
            v[j] = beta2 * v[j] + (1 - beta2) * grad**2
            m_hat = m[j] / (1 - beta1**t)
            v_hat = v[j] / (1 - beta2**t)
            params[j] -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return np.concatenate([params[0].ravel(), params[1], params[2], params[3]])


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    out_dir = Path(__file__).resolve().parent
    data = pd.read_excel(out_dir / "data.xlsx")
    if data.shape[1] != 8:
        raise ValueError(f"Expected 7 input columns and 1 target column; found {data.shape[1]} columns")
    data = data.apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) < 10:
        raise ValueError("At least 10 complete numeric rows are required")
    features = list(data.columns[:-1])
    target_name = str(data.columns[-1])
    x_all = data.iloc[:, :-1].to_numpy(dtype=float)
    y_all = data.iloc[:, -1].to_numpy(dtype=float)
    x_train, x_test, y_train, y_test = train_test_split(
        x_all, y_all, test_size=0.20, random_state=SEED
    )
    x_scaler, y_scaler = StandardScaler(), StandardScaler()
    xs_train = x_scaler.fit_transform(x_train)
    xs_test = x_scaler.transform(x_test)
    ys_train = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    best = sparrow_search(xs_train, ys_train, HIDDEN_UNITS, rng)
    best = bp_fine_tune(best, xs_train, ys_train, HIDDEN_UNITS)
    w1, b1, w2, b2 = unpack(best, xs_train.shape[1], HIDDEN_UNITS)
    pred_scaled = np.tanh(xs_test @ w1 + b1) @ w2 + b2
    y_pred = y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    # MAPE uses a scale-aware floor to remain finite when an observed value is
    # zero or very close to zero.
    denominator_floor = max(float(np.std(y_train)) * 1e-8, 1e-12)
    mape = float(np.mean(np.abs((y_test - y_pred) / np.maximum(np.abs(y_test), denominator_floor))) * 100)
    r2 = float(r2_score(y_test, y_pred))
    baseline = np.full_like(y_test, float(np.mean(y_train)))
    base_rmse = float(np.sqrt(mean_squared_error(y_test, baseline)))
    base_mae = float(mean_absolute_error(y_test, baseline))
    _, error_p = ttest_rel(np.abs(y_test - baseline), np.abs(y_test - y_pred))
    corr, corr_p = pearsonr(y_test, y_pred)

    # Permutation importance is the increase in test MSE after shuffling each
    # standardized feature; fixed RNG makes the ranking reproducible.
    base_mse = float(mean_squared_error(y_test, y_pred))
    importance = {}
    for j, name in enumerate(features):
        permuted = xs_test.copy()
        permuted[:, j] = rng.permutation(permuted[:, j])
        pp_scaled = np.tanh(permuted @ w1 + b1) @ w2 + b2
        pp = y_scaler.inverse_transform(pp_scaled.reshape(-1, 1)).ravel()
        importance[name] = float(mean_squared_error(y_test, pp) - base_mse)
    top_feature = max(features, key=lambda name: importance[name])

    metrics = {
        "RMSE": rmse,
        "MAPE_percent": mape,
        "MAE": mae,
        "R2": r2,
        "baseline_RMSE": base_rmse,
        "baseline_MAE": base_mae,
        "paired_absolute_error_p": float(error_p),
        "prediction_target_correlation": float(corr),
        "prediction_correlation_p": float(corr_p),
    }
    print("Holdout performance (SSA-BP):")
    for name, value in metrics.items():
        print(f"{name}: {value:.6g}")
    (out_dir / "performance_metrics.txt").write_text(
        "Holdout performance (SSA-BP)\n" + "\n".join(f"{k}: {v:.10g}" for k, v in metrics.items()) + "\n",
        encoding="utf-8",
    )

    # Export preprocessing values along with every optimized network weight
    # and bias so the CSV captures the complete fitted predictor.
    rows = []
    for i, name in enumerate(features):
        rows.append({"parameter": f"input_mean:{name}", "value": float(x_scaler.mean_[i])})
        rows.append({"parameter": f"input_scale:{name}", "value": float(x_scaler.scale_[i])})
    rows.extend([
        {"parameter": f"target_mean:{target_name}", "value": float(y_scaler.mean_[0])},
        {"parameter": f"target_scale:{target_name}", "value": float(y_scaler.scale_[0])},
    ])
    for i, name in enumerate(features):
        for h in range(HIDDEN_UNITS):
            rows.append({"parameter": f"W1[{name},{h}]", "value": float(w1[i, h])})
    for h in range(HIDDEN_UNITS):
        rows.append({"parameter": f"b1[{h}]", "value": float(b1[h])})
        rows.append({"parameter": f"W2[{h}]", "value": float(w2[h])})
    rows.append({"parameter": "b2", "value": float(b2)})
    pd.DataFrame(rows).to_csv(out_dir / "model_parameters.csv", index=False)

    results = {
        "n_rows": int(len(data)),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "rmse": rmse,
        "mae": mae,
        "mape_percent": mape,
        "r2": r2,
        "baseline_rmse": base_rmse,
        "baseline_mae": base_mae,
        "paired_absolute_error_p": float(error_p),
        "prediction_target_correlation": float(corr),
        "prediction_correlation_p": float(corr_p),
        "top_permutation_feature": str(top_feature),
        "top_feature_mse_increase": float(importance[top_feature]),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
