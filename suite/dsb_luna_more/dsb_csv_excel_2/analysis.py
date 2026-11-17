"""STFT image extraction and CNN classification for the supplied time series."""
import json
import os
import random
import warnings

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.signal import stft
from scipy.stats import ttest_ind
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)


def load_series(frame):
    value_cols = [c for c in frame.columns if c != "label"]
    x = frame[value_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    return x, value_cols


def filter_training(frame, x):
    """Drop incomplete, non-finite, constant, or class-conditional robust outliers."""
    y = frame["label"].to_numpy()
    valid = np.isfinite(x).all(axis=1)
    safe = np.where(np.isfinite(x), x, 0.0)
    row_std = np.std(safe, axis=1)
    row_peak = np.max(np.abs(safe), axis=1)
    valid &= row_std > 1e-8
    # Evaluate robust outliers within each class so the two genuine signal regimes
    # are not mistaken for one another.
    for label in np.unique(y):
        rows = y == label
        for values in (row_std, row_peak):
            center = np.median(values[rows & valid]) if np.any(rows & valid) else 0.0
            mad = np.median(np.abs(values[rows & valid] - center)) if np.any(rows & valid) else 0.0
            if mad > 0:
                valid[rows] &= np.abs(values[rows] - center) <= 8.0 * 1.4826 * mad
    return frame.loc[valid].reset_index(drop=True), x[valid]


def spectra(x):
    # 32-sample Hann windows and 24-sample overlap retain temporal localization.
    out = []
    for signal in x:
        _, _, z = stft(signal, fs=1.0, window="hann", nperseg=32,
                       noverlap=24, nfft=32, boundary=None, padded=False)
        out.append(np.abs(z).astype(np.float32))
    return np.stack(out)


def spectral_entropy(spec):
    p = spec.astype(np.float64) ** 2
    p /= np.maximum(p.sum(axis=(1, 2), keepdims=True), 1e-15)
    return -(p * np.log(p + 1e-15)).sum(axis=(1, 2)) / np.log(p.shape[1] * p.shape[2])


class SpectrogramCNN(nn.Module):
    def __init__(self, n_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(16 * 4 * 4, 24),
                                        nn.ReLU(), nn.Linear(24, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def main():
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    if "label" not in train or "label" not in test:
        raise ValueError("train.csv and test.csv must both contain a label column")
    x_train, value_cols = load_series(train)
    x_test, test_cols = load_series(test)
    if value_cols != test_cols:
        raise ValueError("train and test time-series columns do not match")
    labels = sorted(pd.unique(train["label"]).tolist())
    if len(labels) != 2:
        raise ValueError("This CNN pipeline expects exactly two classes")
    label_to_index = {label: i for i, label in enumerate(labels)}
    y_train_all = train["label"].map(label_to_index).to_numpy(dtype=np.int64)
    y_test = test["label"].map(label_to_index).to_numpy(dtype=np.int64)

    filtered, xf = filter_training(train, x_train)
    yf = filtered["label"].map(label_to_index).to_numpy(dtype=np.int64)
    train_spec = spectra(xf)
    test_spec = spectra(x_test)

    # Persist interpretable, flattened STFT magnitudes as the requested spectral image CSV.
    feature_names = [f"freq_{f}_frame_{t}" for f in range(train_spec.shape[1])
                     for t in range(train_spec.shape[2])]
    spectral_frame = pd.DataFrame(train_spec.reshape(len(train_spec), -1), columns=feature_names)
    spectral_frame.insert(0, "label", filtered["label"].to_numpy())
    spectral_frame.to_csv("spectral_images_train.csv", index=False)
    filtered.to_csv("filtered_train.csv", index=False)

    # Text summary includes data quality, class distribution, and curve/spectrum statistics.
    raw_std = np.std(np.where(np.isfinite(x_train), x_train, 0.0), axis=1)
    raw_entropy = spectral_entropy(train_spec)
    lines = [
        "Time-series data analysis",
        f"Training rows: {len(train)}; test rows: {len(test)}; time points per sample: {x_train.shape[1]}.",
        f"Training class counts: {train['label'].value_counts().sort_index().to_dict()}.",
        f"Training rows retained after filtering: {len(filtered)}; removed: {len(train) - len(filtered)}.",
        f"Non-finite values in training signals: {int((~np.isfinite(x_train)).sum())}.",
        "Class-wise signal variability (standard deviation) and normalized STFT spectral entropy:",
    ]
    for i, label in enumerate(labels):
        mask = y_train_all == i
        lines.append(f"  class {label}: n={int(mask.sum())}, mean signal SD={float(raw_std[mask].mean()):.6f}, "
                     f"mean spectral entropy={float(raw_entropy[mask].mean()):.6f}.")
    lines += [
        "Each row is a 200-point one-dimensional signal. STFT magnitude images use a Hann window, "
        "32-point segments, 24-point overlap, and 32 frequency bins.",
        "Visual inspection of the sample curves can be performed from the original row values; "
        "class summaries above quantify their amplitude variation and spectral spread.",
    ]
    with open("data_analysis.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # Log magnitudes are standardized with training-set statistics and reused on test images.
    train_img = np.log1p(train_spec)
    test_img = np.log1p(test_spec)
    mu = float(train_img.mean())
    scale = float(train_img.std()) + 1e-6
    train_img = (train_img - mu) / scale
    test_img = (test_img - mu) / scale
    tx = torch.from_numpy(train_img[:, None].astype(np.float32))
    ty = torch.from_numpy(yf)
    model = SpectrogramCNN(len(labels))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(tx, ty), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    model.train()
    for _ in range(14):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
    torch.save({"state_dict": model.state_dict(), "labels": labels,
                "mean": mu, "scale": scale, "seed": SEED}, "cnn_model.h5")

    # Reload the saved artifact and evaluate on the provided test set.
    checkpoint = torch.load("cnn_model.h5", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(test_img[:, None].astype(np.float32)))
        probs = torch.softmax(logits, dim=1).numpy()
    pred = probs.argmax(axis=1)
    correct = pred == y_test
    recalls = []
    eval_rows = []
    for i, label in enumerate(labels):
        mask = y_test == i
        recall = float(correct[mask].mean()) if mask.any() else float("nan")
        recalls.append(recall)
        eval_rows.append({"sample_id": np.arange(len(test))[mask], "true_label": test["label"].to_numpy()[mask],
                          "predicted_label": np.asarray(labels, dtype=object)[pred[mask]],
                          "probability_class_0": probs[mask, 0], "probability_class_1": probs[mask, 1],
                          "correct": correct[mask]})
    pd.concat([pd.DataFrame(r) for r in eval_rows], ignore_index=True).sort_values("sample_id").to_csv(
        "model_evaluation_results.csv", index=False)

    # Data-backed results for the accompanying report.
    class_masks = [y_train_all == i for i in range(len(labels))]
    std_means = [float(raw_std[m].mean()) for m in class_masks]
    entropy_means = [float(raw_entropy[m].mean()) for m in class_masks]
    # Mean concentration of energy in the strongest frequency bin, averaged over frames.
    concentration = train_spec.astype(np.float64) ** 2
    concentration /= np.maximum(concentration.sum(axis=1, keepdims=True), 1e-15)
    conc_rows = concentration.max(axis=1).mean(axis=1)
    conc_means = [float(conc_rows[m].mean()) for m in class_masks]
    best_recall_idx = int(np.argmax(recalls))
    results = {
        "n_train_raw": int(len(train)), "n_train_filtered": int(len(filtered)),
        "n_test": int(len(test)), "n_time_points": int(x_train.shape[1]),
        "class_0_train_n": int((train["label"] == labels[0]).sum()),
        "class_1_train_n": int((train["label"] == labels[1]).sum()),
        "class_0_mean_signal_sd": std_means[0], "class_1_mean_signal_sd": std_means[1],
        "signal_sd_ttest_p": float(ttest_ind(raw_std[class_masks[0]], raw_std[class_masks[1]], equal_var=False).pvalue),
        "class_0_mean_spectral_entropy": entropy_means[0],
        "class_1_mean_spectral_entropy": entropy_means[1],
        "spectral_entropy_ttest_p": float(ttest_ind(raw_entropy[class_masks[0]], raw_entropy[class_masks[1]], equal_var=False).pvalue),
        "class_0_mean_frequency_concentration": conc_means[0],
        "class_1_mean_frequency_concentration": conc_means[1],
        "frequency_concentration_ttest_p": float(ttest_ind(conc_rows[class_masks[0]], conc_rows[class_masks[1]], equal_var=False).pvalue),
        "test_accuracy": float(correct.mean()),
        "class_0_test_recall": float(recalls[0]), "class_1_test_recall": float(recalls[1]),
        "top_recall_class": f"class {labels[best_recall_idx]}",
        "top_signal_sd_class": f"class {labels[int(np.argmax(std_means))]}",
    }
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
