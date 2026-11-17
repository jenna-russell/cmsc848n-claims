#!/usr/bin/env python3
"""Clean Double Color Ball draws, tune/evaluate a small CNN, and predict the next draw."""
import csv
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 0
SEQ_LEN = 12
HERE = Path(__file__).resolve().parent


def read_draws(path):
    draws = []
    rejected = 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = re.split(r"[\s,;]+", line.strip())
        if len(fields) != 7:
            if line.strip():
                rejected += 1
            continue
        try:
            nums = [int(x) for x in fields]
        except ValueError:
            rejected += 1
            continue
        reds, blue = nums[:6], nums[6]
        if (len(set(reds)) != 6 or any(n < 1 or n > 33 for n in reds)
                or blue < 1 or blue > 16):
            rejected += 1
            continue
        draws.append(sorted(reds) + [blue])
    if len(draws) <= SEQ_LEN + 10:
        raise ValueError("Not enough valid draws for sequence modeling and evaluation.")
    return np.asarray(draws, dtype=np.int64), rejected


def write_draw_csv(path, draws):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["red1", "red2", "red3", "red4", "red5", "red6", "blue"])
        w.writerows(draws.tolist())


def encode_draws(draws):
    x = np.zeros((len(draws), 49), dtype=np.float32)
    for i, row in enumerate(draws):
        x[i, row[:6] - 1] = 1.0
        x[i, 33 + row[6] - 1] = 1.0
    return x


def make_samples(encoded, targets):
    xs, ys, target_ids = [], [], []
    for t in targets:
        if t >= SEQ_LEN:
            xs.append(encoded[t - SEQ_LEN:t])
            ys.append(encoded[t])
            target_ids.append(t)
    return (np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32),
            np.asarray(target_ids, dtype=np.int64))


class DrawCNN(nn.Module):
    def __init__(self, channels, kernel):
        super().__init__()
        pad = kernel // 2
        self.features = nn.Sequential(
            nn.Conv1d(49, channels, kernel, padding=pad), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=pad), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(channels, 64), nn.ReLU(), nn.Linear(64, 49),
        )

    def forward(self, x):
        return self.features(x.transpose(1, 2))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def fit_model(x_train, y_train, x_val, y_val, channels, kernel, lr, epochs=45):
    seed_everything(SEED + channels + kernel)
    model = DrawCNN(channels, kernel)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    best_state, best_loss, best_epoch, stale = None, float("inf"), 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(torch.from_numpy(x_val)), torch.from_numpy(y_val)).item())
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state)
    return model, best_loss, best_epoch


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(x))).cpu().numpy()


def decode(scores):
    red = (np.argsort(scores[:33])[-6:] + 1).tolist()
    blue = int(np.argmax(scores[33:]) + 1)
    return sorted(red) + [blue]


def hit_metrics(predictions, truth):
    red_hits, blue_hits, exact, total_hits = [], [], [], []
    for p, y in zip(predictions, truth):
        if len(y) == 49:
            y = decode(y)
        rh = len(set(p[:6]) & set(y[:6]))
        bh = int(p[6] == y[6])
        red_hits.append(rh)
        blue_hits.append(bh)
        exact.append(int(rh == 6 and bh == 1))
        total_hits.append(rh + bh)
    return {
        "red_hits_per_draw": float(np.mean(red_hits)),
        "blue_accuracy": float(np.mean(blue_hits)),
        "exact_draw_accuracy": float(np.mean(exact)),
        "total_hits_per_draw": float(np.mean(total_hits)),
    }


def frequency_predictions(history_by_target):
    out = []
    for history in history_by_target:
        red_counts = np.bincount(history[:, :6].ravel(), minlength=34)[1:]
        blue_counts = np.bincount(history[:, 6], minlength=17)[1:]
        red = (np.argsort(red_counts, kind="stable")[-6:] + 1).tolist()
        blue = int(np.argmax(blue_counts) + 1)
        out.append(sorted(red) + [blue])
    return out


def write_training_log(path, rows):
    fields = ["channels", "kernel_size", "learning_rate", "best_epoch", "validation_bce", "validation_red_hits_per_draw", "validation_blue_accuracy"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    seed_everything(SEED)
    draws, rejected = read_draws(HERE / "data.txt")
    write_draw_csv(HERE / "cleaned_data.csv", draws)

    n = len(draws)
    split = int(math.floor(n * 0.8))
    write_draw_csv(HERE / "train_set.csv", draws[:split])
    write_draw_csv(HERE / "test_set.csv", draws[split:])
    encoded = encode_draws(draws)
    tr_x, tr_y, tr_ids = make_samples(encoded, np.arange(SEQ_LEN, split))
    # The validation block is the latest 15% of training targets.
    val_start = max(SEQ_LEN + 1, int(len(tr_x) * 0.85))
    x_fit, y_fit = tr_x[:val_start], tr_y[:val_start]
    x_val, y_val = tr_x[val_start:], tr_y[val_start:]
    if len(x_val) == 0:
        raise ValueError("The training partition is too small for validation.")

    tuning_rows, candidates = [], []
    for channels, kernel, lr in [(16, 3, 0.003), (32, 3, 0.003), (16, 5, 0.001)]:
        model, val_loss, best_epoch = fit_model(x_fit, y_fit, x_val, y_val, channels, kernel, lr)
        val_preds = [decode(row) for row in predict(model, x_val)]
        vm = hit_metrics(val_preds, y_val)
        tuning_rows.append({"channels": channels, "kernel_size": kernel, "learning_rate": lr,
                            "best_epoch": best_epoch, "validation_bce": val_loss,
                            "validation_red_hits_per_draw": vm["red_hits_per_draw"],
                            "validation_blue_accuracy": vm["blue_accuracy"]})
        candidates.append((val_loss, channels, kernel, lr, best_epoch))
    write_training_log(HERE / "training_log.csv", tuning_rows)

    _, channels, kernel, lr, epochs = min(candidates, key=lambda item: item[0])
    final_model, _, _ = fit_model(tr_x, tr_y, tr_x, tr_y, channels, kernel, lr, epochs=epochs)
    test_targets = np.arange(split, n)
    te_x, te_y, te_ids = make_samples(encoded, test_targets)
    cnn_preds = [decode(row) for row in predict(final_model, te_x)]
    cnn_metrics = hit_metrics(cnn_preds, draws[te_ids])
    freq_preds = frequency_predictions([draws[:i] for i in te_ids])
    freq_metrics = hit_metrics(freq_preds, draws[te_ids])
    rng = np.random.default_rng(SEED)
    random_preds = [sorted(rng.choice(np.arange(1, 34), 6, replace=False).tolist()) +
                    [int(rng.integers(1, 17))] for _ in te_ids]
    random_metrics = hit_metrics(random_preds, draws[te_ids])

    eval_rows = []
    for name, metrics in [("cnn", cnn_metrics), ("frequency_baseline", freq_metrics), ("random_baseline", random_metrics)]:
        for metric, value in metrics.items():
            eval_rows.append({"model": name, "metric": metric, "value": value})
    with (HERE / "evaluation_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "metric", "value"])
        w.writeheader()
        w.writerows(eval_rows)

    next_scores = predict(final_model, encoded[-SEQ_LEN:][None, :, :])[0]
    next_draw = decode(next_scores)
    with (HERE / "predicted_numbers.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["red1", "red2", "red3", "red4", "red5", "red6", "blue"])
        w.writerow(next_draw)

    # Goodness-of-fit summaries compare historical ball counts with the uniform lottery model.
    red_counts = np.bincount(draws[:, :6].ravel(), minlength=34)[1:]
    blue_counts = np.bincount(draws[:, 6], minlength=17)[1:]
    red_expected = float(red_counts.sum() / 33)
    blue_expected = float(blue_counts.sum() / 16)
    red_chi = float(np.sum((red_counts - red_expected) ** 2 / red_expected))
    blue_chi = float(np.sum((blue_counts - blue_expected) ** 2 / blue_expected))
    # Chi-square survival function (integer degrees of freedom).
    from scipy.stats import chi2
    red_p = float(chi2.sf(red_chi, 32))
    blue_p = float(chi2.sf(blue_chi, 15))
    red_top = int(np.argmax(red_counts) + 1)
    blue_top = int(np.argmax(blue_counts) + 1)
    first_half_mean = float(np.mean(draws[:n // 2, 6]))
    second_half_mean = float(np.mean(draws[n // 2:, 6]))
    direction = "higher" if first_half_mean >= second_half_mean else "lower"
    results = {
        "n_valid_draws": int(n), "n_rejected_rows": int(rejected), "n_train_draws": int(split),
        "n_test_draws": int(n - split), "cnn_red_hits_per_draw": float(cnn_metrics["red_hits_per_draw"]),
        "frequency_red_hits_per_draw": float(freq_metrics["red_hits_per_draw"]),
        "random_expected_red_hits_per_draw": float(6 * 6 / 33),
        "cnn_blue_accuracy": float(cnn_metrics["blue_accuracy"]),
        "frequency_blue_accuracy": float(freq_metrics["blue_accuracy"]),
        "cnn_exact_draw_accuracy": float(cnn_metrics["exact_draw_accuracy"]),
        "significance_level": float(0.05),
        "red_uniformity_p": red_p, "blue_uniformity_p": blue_p,
        "top_red_ball": int(red_top), "top_red_count": int(red_counts[red_top - 1]),
        "top_blue_ball": int(blue_top), "top_blue_count": int(blue_counts[blue_top - 1]),
        "first_half_blue_mean": first_half_mean, "second_half_blue_mean": second_half_mean,
        "first_half_blue_direction": direction,
        "predicted_red1": int(next_draw[0]), "predicted_red2": int(next_draw[1]),
        "predicted_red3": int(next_draw[2]), "predicted_red4": int(next_draw[3]),
        "predicted_red5": int(next_draw[4]), "predicted_red6": int(next_draw[5]),
        "predicted_blue": int(next_draw[6]),
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
