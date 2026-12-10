"""End-to-end attention-based graph recurrent analysis for aerial formations.

Run from this directory with ``python analysis.py``.  Each workbook is a
formation; each sheet is a vehicle.  A synchronized sliding window across the
vehicles in a formation is one variable-size graph training example.
"""

import json
import os
import random
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score)
from sklearn.model_selection import train_test_split
from scipy.stats import ttest_ind
from torch import nn


SEED = 0
WINDOW_LENGTH = 10
STEP_SIZE = 5
EPOCHS = 60
HIDDEN_SIZE = 32


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def read_workbooks(data_dir=Path("data")):
    """Read each sheet and return tidy source rows and graph descriptions."""
    frames, graphs = [], []
    paths = sorted(data_dir.glob("data_[1-5].xlsx"))
    if not paths:
        raise FileNotFoundError(f"No data_1.xlsx ... data_5.xlsx files in {data_dir}")
    for path in paths:
        xls = pd.ExcelFile(path)
        vehicle_names = list(xls.sheet_names)
        graph_id = path.stem
        graph_nodes = [{"id": name, "sheet": name} for name in vehicle_names]
        # Fully connected undirected formation graph, represented once per pair.
        graph_edges = [{"source": a, "target": b} for i, a in enumerate(vehicle_names)
                       for b in vehicle_names[i + 1:]]
        graphs.append({"formation_id": graph_id, "source_file": path.name,
                       "nodes": graph_nodes, "edges": graph_edges})
        for name in vehicle_names:
            frame = pd.read_excel(path, sheet_name=name)
            frame.columns = [str(c).strip() for c in frame.columns]
            if frame.shape[1] < 2:
                raise ValueError(f"{path.name}/{name} needs features and a final label column")
            label_col = frame.columns[-1]
            feature_cols = list(frame.columns[:-1])
            if frame[label_col].isna().any() or frame[feature_cols].isna().any().any():
                raise ValueError(f"Missing values found in {path.name}/{name}")
            frame = frame.copy()
            frame["formation_id"] = graph_id
            frame["vehicle_id"] = name
            frame["source_file"] = path.name
            frame["time_index"] = np.arange(len(frame), dtype=int)
            frame.rename(columns={label_col: "label"}, inplace=True)
            frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    feature_cols = [c for c in combined.columns
                    if c not in {"label", "formation_id", "vehicle_id", "source_file", "time_index"}]
    combined = combined[["formation_id", "vehicle_id", "source_file", "time_index"] +
                        feature_cols + ["label"]]
    combined.to_csv("combined_data.csv", index=False)
    with open("graph_structure.json", "w", encoding="utf-8") as f:
        json.dump({"description": "One fully connected graph per workbook; nodes are vehicles.",
                   "graphs": graphs}, f, indent=2)
    return combined, graphs, feature_cols


def make_segments(combined, feature_cols):
    """Create synchronized graph windows and a vehicle-window CSV table."""
    records, graph_windows = [], {}
    for formation_id, formation in combined.groupby("formation_id", sort=True):
        vehicles = list(formation["vehicle_id"].drop_duplicates())
        arrays = {}
        lengths = []
        for vehicle in vehicles:
            rows = formation[formation.vehicle_id == vehicle].sort_values("time_index")
            arrays[vehicle] = (rows[feature_cols].to_numpy(dtype=np.float32),
                               rows["label"].to_numpy())
            lengths.append(len(rows))
        # A graph's synchronized timeline ends at the shortest vehicle series.
        n_steps = min(lengths)
        for start in range(0, n_steps - WINDOW_LENGTH + 1, STEP_SIZE):
            end = start + WINDOW_LENGTH
            graph_window_id = f"{formation_id}_w{start}"
            node_x, node_y = [], []
            for vehicle in vehicles:
                x, y = arrays[vehicle]
                xw, yw = x[start:end], y[start:end]
                # Majority label is the window target; original per-step labels
                # remain explicitly available in label_t0 ... label_t{L-1}.
                label_values, counts = np.unique(yw, return_counts=True)
                target = label_values[np.argmax(counts)]
                record = {"formation_id": formation_id, "graph_window_id": graph_window_id,
                          "vehicle_id": vehicle, "window_start": start,
                          "window_end_exclusive": end, "label": target}
                record.update({f"label_t{t}": yw[t] for t in range(WINDOW_LENGTH)})
                for t in range(WINDOW_LENGTH):
                    for j, col in enumerate(feature_cols):
                        record[f"{col}_t{t}"] = float(xw[t, j])
                records.append(record)
                node_x.append(xw)
                node_y.append(target)
            graph_windows[graph_window_id] = {
                "formation_id": formation_id, "vehicles": vehicles,
                "x": np.stack(node_x), "y": np.asarray(node_y, dtype=np.int64),
                "start": start,
            }
    segmented = pd.DataFrame(records)
    segmented.to_csv("segmented_data.csv", index=False)
    return segmented, graph_windows


class GraphRecurrentAttention(nn.Module):
    """GRU encodes each vehicle's history; self-attention passes graph context."""
    def __init__(self, feature_count, hidden_size, class_count):
        super().__init__()
        self.gru = nn.GRU(feature_count, hidden_size, batch_first=True)
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.value = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.classifier = nn.Linear(hidden_size, class_count)
        self.scale = hidden_size ** -0.5

    def forward(self, x):
        # x is [vehicle nodes, time steps, features].
        _, hidden = self.gru(x)
        h = hidden[-1]
        attention = torch.softmax((self.query(h) @ self.key(h).T) * self.scale, dim=-1)
        context = attention @ self.value(h)
        return self.classifier(self.norm(h + context))


def macro_metrics(y_true, y_pred):
    return (float(accuracy_score(y_true, y_pred)),
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)))


def main():
    set_seeds()
    combined, graphs, feature_cols = read_workbooks()
    segmented, graph_windows = make_segments(combined, feature_cols)
    graph_ids = sorted(graph_windows)
    group_labels = [int(pd.Series(graph_windows[g]["y"]).mode().iloc[0]) for g in graph_ids]
    # Split whole synchronized graph windows to avoid putting nodes from the
    # same window in both partitions.  This preserves the requested 70:30 ratio.
    stratify = group_labels if min(pd.Series(group_labels).value_counts()) >= 2 else None
    train_ids, test_ids = train_test_split(graph_ids, test_size=0.30,
                                           random_state=SEED, stratify=stratify)
    train_ids, test_ids = set(train_ids), set(test_ids)
    train_df = segmented[segmented.graph_window_id.isin(train_ids)].copy()
    test_df = segmented[segmented.graph_window_id.isin(test_ids)].copy()
    train_df.to_csv("train_data.csv", index=False)
    test_df.to_csv("test_data.csv", index=False)

    classes = sorted(int(x) for x in combined.label.unique())
    if len(classes) < 2:
        raise ValueError("At least two distinct label classes are required for classification")
    class_to_idx = {label: i for i, label in enumerate(classes)}
    model = GraphRecurrentAttention(len(feature_cols), HIDDEN_SIZE, len(classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    logs = []
    ordered_train = sorted(train_ids)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        random.Random(SEED + epoch).shuffle(ordered_train)
        total_loss, n_nodes = 0.0, 0
        for graph_id in ordered_train:
            sample = graph_windows[graph_id]
            x = torch.tensor(sample["x"], dtype=torch.float32)
            y = torch.tensor([class_to_idx[int(v)] for v in sample["y"]], dtype=torch.long)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(y)
            n_nodes += len(y)
        model.eval()
        truths, predictions = [], []
        with torch.no_grad():
            for graph_id in sorted(train_ids):
                sample = graph_windows[graph_id]
                pred = model(torch.tensor(sample["x"], dtype=torch.float32)).argmax(1).numpy()
                truths.extend(class_to_idx[int(v)] for v in sample["y"])
                predictions.extend(pred.tolist())
        accuracy, recall, f1 = macro_metrics(truths, predictions)
        logs.append({"epoch": epoch, "loss": total_loss / max(n_nodes, 1),
                     "accuracy": accuracy, "recall": recall, "f1_score": f1})
    pd.DataFrame(logs).to_csv("training_metrics.csv", index=False)

    # Save a portable PyTorch checkpoint under the requested .h5 filename.
    # The runtime intentionally has no TensorFlow/HDF5 dependency; load with
    # torch.load("trained_model.h5", map_location="cpu", weights_only=False).
    torch.save({"architecture": "GraphRecurrentAttention",
                "feature_columns": feature_cols, "classes": classes,
                "hidden_size": HIDDEN_SIZE, "window_length": WINDOW_LENGTH,
                "step_size": STEP_SIZE, "state_dict": model.state_dict()},
               "trained_model.h5")

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for graph_id in sorted(test_ids):
            sample = graph_windows[graph_id]
            pred = model(torch.tensor(sample["x"], dtype=torch.float32)).argmax(1).numpy()
            y_true.extend(int(v) for v in sample["y"])
            y_pred.extend(classes[int(v)] for v in pred)
    report = classification_report(y_true, y_pred, labels=classes, zero_division=0)
    Path("classification_report.txt").write_text(report, encoding="utf-8")
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm, cmap="Blues")
    ax.set(title="Test-set confusion matrix", xlabel="Predicted label", ylabel="True label")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Vehicle windows")
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Data-derived summary values used by report.json.
    result = {
        "n_formations": int(len(graphs)),
        "n_vehicles": int(sum(len(g["nodes"]) for g in graphs)),
        "n_graph_windows": int(len(graph_windows)),
        "n_segmented_vehicle_windows": int(len(segmented)),
        "n_train_graph_windows": int(len(train_ids)),
        "n_test_graph_windows": int(len(test_ids)),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "n_test_label_0": int(sum(v == 0 for v in y_true)),
        "n_test_label_1": int(sum(v == 1 for v in y_true)),
    }
    # Per-class test recall supports direct, data-backed class comparisons.
    for label in classes:
        mask = np.asarray(y_true) == label
        result[f"test_recall_label_{label}"] = float(
            recall_score(np.asarray(y_true)[mask], np.asarray(y_pred)[mask],
                         labels=[label], average="macro", zero_division=0))
    for label in classes:
        vals = combined.loc[combined.label == label, feature_cols[0]].to_numpy(dtype=float)
        result[f"mean_{feature_cols[0]}_label_{label}"] = float(np.mean(vals))
    labels_present = sorted(int(v) for v in combined.label.unique())
    if 0 in labels_present and 1 in labels_present:
        a = combined.loc[combined.label == 0, feature_cols[0]].to_numpy(dtype=float)
        b = combined.loc[combined.label == 1, feature_cols[0]].to_numpy(dtype=float)
        result[f"{feature_cols[0]}_label_ttest_p"] = float(ttest_ind(a, b, equal_var=False).pvalue)
    # Formation ranking uses the raw row count, not vehicle-window count.
    sizes = combined.groupby("formation_id").size().sort_values(ascending=False)
    result["largest_formation"] = str(sizes.index[0])
    result["largest_formation_rows"] = int(sizes.iloc[0])
    label_counts = combined["label"].value_counts().sort_values(ascending=False)
    top_label = int(label_counts.index[0])
    result["top_label"] = str(top_label)
    result["n_top_label_rows"] = int(label_counts.iloc[0])
    result["n_runner_up_label_rows"] = int(label_counts.iloc[1])
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
