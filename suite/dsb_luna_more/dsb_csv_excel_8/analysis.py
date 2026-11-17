import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent


def read_samples(filename):
    frame = pd.read_csv(ROOT / filename)
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(axis=1, how="all").dropna(axis=0, how="any")
    if frame.empty:
        raise ValueError(f"No numeric samples found in {filename}")
    return frame.to_numpy(dtype=np.float32)


positive = read_samples("positive.csv")
negative = read_samples("negative.csv")
if positive.shape[1] != negative.shape[1]:
    raise ValueError("positive.csv and negative.csv must have matching feature counts")
if positive.shape[1] == 0:
    raise ValueError("Input files must contain at least one feature")
feature_count = int(positive.shape[1])
X = np.concatenate([positive, negative], axis=0)
y = np.concatenate([np.ones(len(positive), dtype=np.int64),
                    np.zeros(len(negative), dtype=np.int64)])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED, stratify=y
)
mean = X_train.mean(axis=0)
scale = X_train.std(axis=0)
scale[scale == 0] = 1.0
X_train = (X_train - mean) / scale
X_test = (X_test - mean) / scale

class BPNetwork(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 2),
            torch.nn.ReLU(),
            torch.nn.Linear(2, 1),
            torch.nn.Sigmoid(),
        )

    def forward(self, x):
        return self.layers(x)


model = BPNetwork(feature_count)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = torch.nn.BCELoss()
train_x = torch.tensor(X_train, dtype=torch.float32)
train_y = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
for _ in range(250):
    model.train()
    optimizer.zero_grad()
    probabilities = model(train_x)
    loss = criterion(probabilities, train_y)
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    test_probabilities = model(torch.tensor(X_test, dtype=torch.float32)).numpy().ravel()
y_pred = (test_probabilities >= 0.5).astype(np.int64)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
fpr, tpr, _ = roc_curve(y_test, test_probabilities)
auc = roc_auc_score(y_test, test_probabilities)

fig, ax = plt.subplots(figsize=(5, 4))
img = ax.imshow(cm, cmap="Blues")
ax.set(title="Confusion Matrix", xlabel="Predicted label", ylabel="True label")
ax.set_xticks([0, 1], ["negative", "positive"])
ax.set_yticks([0, 1], ["negative", "positive"])
threshold = cm.max() / 2 if cm.size else 0
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                color="white" if cm[i, j] > threshold else "black")
fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(ROOT / "confusion_matrix.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(fpr, tpr, label=f"BP neural network (AUC = {auc:.3f})", color="darkorange")
ax.plot([0, 1], [0, 1], linestyle="--", color="navy", label="Chance")
ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate",
       ylabel="True positive rate", title="ROC Curve")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(ROOT / "roc_curve.png", dpi=160)
plt.close(fig)

# Dataset-level comparisons use each sample's average across its features.
pos_sample_means = positive.mean(axis=1)
neg_sample_means = negative.mean(axis=1)
feature_gaps = np.abs(positive.mean(axis=0) - negative.mean(axis=0))
top_feature_index = int(np.argmax(feature_gaps))

results = {
    "n_positive_samples": int(len(positive)),
    "n_negative_samples": int(len(negative)),
    "n_features": int(feature_count),
    "n_test_samples": int(len(y_test)),
    "chance_level_auc": float(1.0 / len(np.unique(y))),
    "test_accuracy": float(accuracy_score(y_test, y_pred)),
    "test_precision_positive": float(precision_score(y_test, y_pred, zero_division=0)),
    "test_recall_positive": float(recall_score(y_test, y_pred, zero_division=0)),
    "test_recall_negative": float(recall_score(y_test, y_pred, pos_label=0, zero_division=0)),
    "test_f1_positive": float(f1_score(y_test, y_pred, zero_division=0)),
    "test_roc_auc": float(auc),
    "test_true_negative": int(cm[0, 0]),
    "test_false_positive": int(cm[0, 1]),
    "test_false_negative": int(cm[1, 0]),
    "test_true_positive": int(cm[1, 1]),
    "positive_mean_sample_feature_value": float(pos_sample_means.mean()),
    "negative_mean_sample_feature_value": float(neg_sample_means.mean()),
    "positive_feature_0_mean": float(positive[:, 0].mean()),
    "negative_feature_0_mean": float(negative[:, 0].mean()),
    "feature_0_name": str("feature_0"),
    "top_mean_gap_feature": str(f"feature_{top_feature_index}"),
    "top_mean_gap": float(feature_gaps[top_feature_index]),
}
(ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
