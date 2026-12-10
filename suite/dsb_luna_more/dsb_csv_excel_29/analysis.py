"""Train a small deterministic PyTorch LSTM and forecast the requested dates."""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn


SEED = 0
TRAIN_START = "2023-01-01"
TRAIN_END = "2023-05-31"
FORECAST_START = "2023-06-01"
FORECAST_END = "2023-07-19"
SEQUENCE_LENGTH = 14


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


class ForecastLSTM(nn.Module):
    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(x)
        return self.output(sequence_output[:, -1, :])


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def main() -> None:
    seed_everything()
    root = Path(__file__).resolve().parent
    raw = pd.read_csv(root / "data.csv", parse_dates=["Date"])
    if not {"Date", "Value1"}.issubset(raw.columns):
        raise ValueError("data.csv must contain Date and Value1 columns")
    if raw["Date"].duplicated().any():
        raise ValueError("Date values must be unique")
    raw = raw.sort_values("Date").set_index("Date")

    train_index = pd.date_range(TRAIN_START, TRAIN_END, freq="D")
    forecast_index = pd.date_range(FORECAST_START, FORECAST_END, freq="D")
    train_series = raw["Value1"].reindex(train_index)
    actual_series = raw["Value1"].reindex(forecast_index)
    if train_series.isna().any() or actual_series.isna().any():
        raise ValueError("The requested training and forecast dates must all have Value1 data")

    train_values = train_series.to_numpy(dtype=np.float32)
    mean = float(train_values.mean())
    scale = float(train_values.std())
    if scale == 0.0:
        scale = 1.0
    scaled = (train_values - mean) / scale

    x = np.stack(
        [scaled[i : i + SEQUENCE_LENGTH] for i in range(len(scaled) - SEQUENCE_LENGTH)]
    )
    y = scaled[SEQUENCE_LENGTH:]
    x_tensor = torch.from_numpy(x[:, :, None].astype(np.float32))
    y_tensor = torch.from_numpy(y[:, None].astype(np.float32))

    model = ForecastLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_function = nn.MSELoss()
    model.train()
    for _ in range(250):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(x_tensor), y_tensor)
        loss.backward()
        optimizer.step()

    model.eval()
    history = list(scaled)
    scaled_forecasts = []
    with torch.no_grad():
        for _ in forecast_index:
            input_window = torch.tensor(
                history[-SEQUENCE_LENGTH:], dtype=torch.float32
            ).view(1, SEQUENCE_LENGTH, 1)
            next_value = float(model(input_window).item())
            scaled_forecasts.append(next_value)
            history.append(next_value)
    lstm_forecast = np.asarray(scaled_forecasts, dtype=np.float64) * scale + mean
    actual = actual_series.to_numpy(dtype=np.float64)

    # Persistence repeats the final training observation. The trend baseline
    # extrapolates the least-squares line fit to the training observations.
    naive_forecast = np.full(len(forecast_index), train_values[-1], dtype=np.float64)
    train_x = np.arange(len(train_values), dtype=np.float64)
    slope, intercept = np.polyfit(train_x, train_values.astype(np.float64), 1)
    trend_x = np.arange(len(train_values), len(train_values) + len(forecast_index))
    trend_forecast = intercept + slope * trend_x

    predictions = pd.DataFrame(
        {
            "Date": forecast_index.strftime("%Y-%m-%d"),
            "Prediction": lstm_forecast,
            "Actual": actual,
            "Persistence_Baseline": naive_forecast,
            "Linear_Trend_Baseline": trend_forecast,
        }
    )
    predictions.to_csv(root / "predictions.csv", index=False, float_format="%.8f")

    metrics = {
        "n_training_days": int(len(train_values)),
        "n_forecast_days": int(len(forecast_index)),
        "training_value1_mean": float(mean),
        "forecast_actual_value1_mean": float(actual.mean()),
        "forecast_lstm_mean": float(lstm_forecast.mean()),
        "forecast_lstm_mae": mae(actual, lstm_forecast),
        "forecast_persistence_mae": mae(actual, naive_forecast),
        "forecast_trend_mae": mae(actual, trend_forecast),
        "forecast_lstm_rmse": rmse(actual, lstm_forecast),
        "forecast_persistence_rmse": rmse(actual, naive_forecast),
        "forecast_trend_rmse": rmse(actual, trend_forecast),
        "forecast_lstm_bias": float(np.mean(lstm_forecast - actual)),
    }
    mae_by_model = {
        "LSTM": metrics["forecast_lstm_mae"],
        "persistence": metrics["forecast_persistence_mae"],
        "linear trend": metrics["forecast_trend_mae"],
    }
    metrics["lowest_mae_model"] = str(min(mae_by_model, key=mae_by_model.get))

    with (root / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, allow_nan=False)
        handle.write("\n")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(train_index, train_values, color="#52606d", lw=1.4, label="Training Value1")
    ax.plot(forecast_index, actual, color="#111827", lw=1.6, label="Observed Value1")
    ax.plot(forecast_index, lstm_forecast, color="#2563eb", lw=2, label="LSTM forecast")
    ax.plot(forecast_index, naive_forecast, color="#d97706", lw=1.2, ls="--", label="Persistence baseline")
    ax.plot(forecast_index, trend_forecast, color="#059669", lw=1.2, ls=":", label="Linear trend baseline")
    ax.axvline(pd.Timestamp(FORECAST_START), color="#6b7280", lw=1, alpha=0.7)
    ax.set(title="Value1: LSTM forecast and observed values", xlabel="Date", ylabel="Value1")
    ax.grid(alpha=0.22)
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(root / "predictions_chart.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
