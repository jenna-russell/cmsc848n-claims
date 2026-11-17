"""Train and evaluate a reproducible multi-output simulation surrogate."""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


SEED = 42
INPUT_FILE = Path("date.csv")
RESULTS_DIR = Path("results")
INPUT_COLUMNS = ["X", "Y"]
TARGET_COLUMNS = ["ff", "ft", "tt", "tf"]


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    df = pd.read_csv(INPUT_FILE)
    required = INPUT_COLUMNS + TARGET_COLUMNS
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[required].dropna()
    if len(df) < 10:
        raise ValueError("At least 10 complete rows are required")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Input data contains non-finite values")

    x = df[INPUT_COLUMNS]
    y = df[TARGET_COLUMNS]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=SEED
    )

    model = ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=1,
        max_features=1.0,
        n_jobs=-1,
        random_state=0,
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)

    per_target_r2 = r2_score(y_test, predicted, multioutput="raw_values")
    per_target_mae = mean_absolute_error(y_test, predicted, multioutput="raw_values")
    per_target_rmse = np.sqrt(mean_squared_error(y_test, predicted, multioutput="raw_values"))
    mean_r2 = float(r2_score(y_test, predicted, multioutput="uniform_average"))
    best_index = int(np.argmax(per_target_r2))

    results = {
        "n_rows": int(len(df)),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "test_fraction": float(len(x_test) / len(df)),
        "mean_test_r2": mean_r2,
        "mean_test_mae": float(mean_absolute_error(y_test, predicted)),
        "mean_test_rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
        "best_r2_target": str(TARGET_COLUMNS[best_index]),
    }
    for i, target in enumerate(TARGET_COLUMNS):
        results[f"r2_{target}"] = float(per_target_r2[i])
        results[f"mae_{target}"] = float(per_target_mae[i])
        results[f"rmse_{target}"] = float(per_target_rmse[i])
    results["best_target_r2"] = float(per_target_r2[best_index])

    # Preserve the holdout metrics above, then train the deliverable on all
    # available complete observations for the best use of the supplied data.
    model.fit(x, y)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dump(model, RESULTS_DIR / "model.pkl")
    with (RESULTS_DIR / "acc.txt").open("w", encoding="utf-8") as f:
        f.write(f"Mean held-out R² (uniform average): {mean_r2:.6f}\n")
        for i, target in enumerate(TARGET_COLUMNS):
            f.write(
                f"{target}: R²={per_target_r2[i]:.6f}, "
                f"MAE={per_target_mae[i]:.6f}, RMSE={per_target_rmse[i]:.6f}\n"
            )
    with Path("results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
