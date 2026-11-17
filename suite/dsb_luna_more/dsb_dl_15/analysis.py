"""Deterministic PyTorch training, magnitude pruning, and evaluation pipeline."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 0
PRUNE_RATIO = 0.20
EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 1e-3


def seed_everything(seed: int = SEED) -> None:
    """Fix Python, NumPy, and PyTorch randomness for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


class NeuralNetwork(nn.Module):
    """Compact feed-forward classifier for numeric tabular features."""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute classification accuracy on a tensor dataset."""
    model.eval()
    with torch.no_grad():
        predicted = model(x).argmax(dim=1)
    return float((predicted == y).float().mean().item())


def train_model(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                epochs: int = EPOCHS, masks: dict[str, torch.Tensor] | None = None) -> None:
    """Train with Adam; reapply optional binary masks after every update."""
    loader = DataLoader(TensorDataset(x, y), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            if masks is not None:
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        if name in masks:
                            parameter.mul_(masks[name])


def main() -> None:
    seed_everything()
    root = Path(__file__).resolve().parent
    train_df = pd.read_csv(root / "train.csv")
    test_df = pd.read_csv(root / "test.csv")
    if "target" not in train_df or "target" not in test_df:
        raise ValueError("Both CSV files must contain a 'target' column.")
    feature_cols = [column for column in train_df.columns if column != "target"]
    if not feature_cols or any(column not in test_df.columns for column in feature_cols):
        raise ValueError("Training and test feature columns must match.")
    if train_df[feature_cols].isna().any().any() or test_df[feature_cols].isna().any().any():
        raise ValueError("This pipeline expects numeric feature values without missing data.")

    # Encode labels consistently and standardize using training-set statistics only.
    categories = sorted(train_df["target"].unique().tolist())
    if len(categories) < 2:
        raise ValueError("The training target must contain at least two classes.")
    label_map = {label: index for index, label in enumerate(categories)}
    if not set(test_df["target"].unique()).issubset(label_map):
        raise ValueError("Test data contains a target class absent from training data.")
    train_y_np = train_df["target"].map(label_map).to_numpy(dtype=np.int64)
    test_y_np = test_df["target"].map(label_map).to_numpy(dtype=np.int64)
    train_x_np = train_df[feature_cols].to_numpy(dtype=np.float32)
    test_x_np = test_df[feature_cols].to_numpy(dtype=np.float32)
    means = train_x_np.mean(axis=0)
    scales = train_x_np.std(axis=0)
    scales[scales == 0] = 1.0
    train_x_np = (train_x_np - means) / scales
    test_x_np = (test_x_np - means) / scales
    x_train = torch.tensor(train_x_np, dtype=torch.float32)
    y_train = torch.tensor(train_y_np, dtype=torch.long)
    x_test = torch.tensor(test_x_np, dtype=torch.float32)
    y_test = torch.tensor(test_y_np, dtype=torch.long)

    # Train and save the unpruned model weights.
    model = NeuralNetwork(len(feature_cols), len(categories))
    train_model(model, x_train, y_train)
    torch.save(model.state_dict(), root / "trained_model.pth")
    trained_accuracy = accuracy(model, x_test, y_test)

    # Save each learned parameter tensor's L1 norm (sum of its absolute values).
    norm_rows = []
    for name, parameter in model.named_parameters():
        if name.endswith("weight"):
            norm_rows.append({"parameter": name, "l1_norm": float(parameter.detach().abs().sum().item())})
    pd.DataFrame(norm_rows).to_csv(root / "l1_norms.csv", index=False)

    # Global unstructured magnitude pruning: remove the smallest individual
    # weights across all Linear weight matrices and retain a mask for fine-tuning.
    weight_parameters = {name: parameter for name, parameter in model.named_parameters()
                         if name.endswith("weight")}
    all_magnitudes = torch.cat([parameter.detach().abs().flatten()
                                for parameter in weight_parameters.values()])
    prune_count = int(PRUNE_RATIO * all_magnitudes.numel())
    masks: dict[str, torch.Tensor] = {}
    # One global stable sort ensures that the lowest magnitudes across every
    # layer are selected, with deterministic handling of equal magnitudes.
    global_order = torch.argsort(all_magnitudes, stable=True)
    prune_indices = set(global_order[:prune_count].tolist())
    offset = 0
    with torch.no_grad():
        for name, parameter in weight_parameters.items():
            mask = torch.ones_like(parameter)
            flat_mask = mask.flatten()
            for index in range(parameter.numel()):
                if offset + index in prune_indices:
                    flat_mask[index] = 0
            offset += parameter.numel()
            masks[name] = mask
            parameter.mul_(mask)
    torch.save(model.state_dict(), root / "pruned_model.pth")
    pruned_accuracy = accuracy(model, x_test, y_test)
    actual_sparsity = sum(int((mask == 0).sum().item()) for mask in masks.values()) / all_magnitudes.numel()

    # Fine-tune the sparse network and keep every pruned connection at zero.
    train_model(model, x_train, y_train, epochs=20, masks=masks)
    torch.save(model.state_dict(), root / "fine_tuned_model.pth")
    fine_tuned_accuracy = accuracy(model, x_test, y_test)

    # Create data-derived, auditable results for report.json.
    majority_label = int(np.bincount(train_y_np).argmax())
    majority_accuracy = float((test_y_np == majority_label).mean())
    associations = []
    target_numeric = train_y_np.astype(float)
    for index, column in enumerate(feature_cols):
        values = train_df[column].to_numpy(dtype=float)
        corr = float(np.corrcoef(values, target_numeric)[0, 1])
        if not np.isfinite(corr):
            corr = 0.0
        associations.append((column, abs(corr), corr))
    top_feature, top_abs_corr, top_corr = max(associations, key=lambda row: (row[1], row[0]))
    results = {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_features": int(len(feature_cols)),
        "n_classes": int(len(categories)),
        "trained_test_accuracy": float(trained_accuracy),
        "majority_baseline_accuracy": float(majority_accuracy),
        "pruned_test_accuracy": float(pruned_accuracy),
        "fine_tuned_test_accuracy": float(fine_tuned_accuracy),
        "pruning_ratio": float(PRUNE_RATIO),
        "actual_weight_sparsity": float(actual_sparsity),
        "top_association_feature": str(top_feature),
        "top_feature_abs_correlation": float(top_abs_corr),
        "top_feature_correlation": float(top_corr),
    }
    with (root / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
