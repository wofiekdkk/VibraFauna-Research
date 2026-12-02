
"""
VibraFauna v0.8 — Real 3-axis seismic baseline.

Uses the v0.7 split:
data/real/SeisSavanna_splits_v07/{train,val,test}.csv

Each sample points to:
data/real/SeisSavanna_sharded/seismic_XXX.npy

Model:
    3-channel 1D CNN -> global pooling -> classifier

Preprocessing:
    per-axis standardization on each 2048-sample trace.
    A small amplitude-preserving normalization is used only per trace.

Metrics:
    Accuracy
    Balanced accuracy
    Macro precision
    Macro recall
    Macro F1
    Confusion matrix

This is the first real-data seismic-only baseline.
It is NOT the multimodal model yet.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_sharded"
SPLIT_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_splits_v07"
MODEL_DIR = PROJECT_ROOT / "models" / "real_seismic"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "HOMINIDAE",
    "ELEPHANTIDAE",
    "SUIDAE",
    "BOVIDAE",
    "GIRAFFIDAE",
    "EQUIDAE",
    "NUMIDIDAE",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

SEED = 42
BATCH_SIZE = 32
EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def normalize_trace(x: np.ndarray) -> np.ndarray:
    """
    Per-component robust-ish standardization.
    x: [3, 2048]
    """
    x = np.asarray(x, dtype=np.float32).copy()

    median = np.median(x, axis=1, keepdims=True)
    centered = x - median

    q75 = np.percentile(centered, 75, axis=1, keepdims=True)
    q25 = np.percentile(centered, 25, axis=1, keepdims=True)
    scale = (q75 - q25) / 1.349

    # Fallback for extremely flat channels.
    std = centered.std(axis=1, keepdims=True)
    scale = np.where(scale > 1e-6, scale, std + 1e-6)

    return centered / (scale + 1e-6)


class ShardedSeismicDataset(Dataset):
    def __init__(self, csv_path: Path):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)

        if "class_name" not in self.df.columns:
            raise RuntimeError(f"class_name missing from {csv_path}")

        self.labels = np.array(
            [CLASS_TO_ID[x] for x in self.df["class_name"]],
            dtype=np.int64,
        )

        self.shards = {}
        for shard in self.df["shard"].unique():
            path = DATA_DIR / f"seismic_{int(shard):03d}.npy"
            if not path.exists():
                raise FileNotFoundError(path)
            self.shards[int(shard)] = np.load(path, mmap_mode="r")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        shard = int(row["shard"])
        pos = int(row["index_in_shard"])

        signal = np.asarray(self.shards[shard][pos], dtype=np.float32)
        signal = normalize_trace(signal)

        x = torch.from_numpy(signal)
        y = torch.tensor(self.labels[idx], dtype=torch.long)

        return x, y


class SeismicCNN1D(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.encoder(x))


def class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    counts = train_df["class_name"].value_counts().reindex(CLASSES).fillna(0).values
    counts = np.maximum(counts, 1)

    # Inverse-frequency weights, normalized to mean 1.
    weights = len(train_df) / (len(CLASSES) * counts.astype(np.float32))
    weights = weights / weights.mean()

    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    y_true = []
    y_pred = []

    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = criterion(logits, y)

        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        total_loss += loss.item() * y.size(0)
        y_true.extend(y.detach().cpu().numpy().tolist())
        y_pred.extend(logits.argmax(dim=1).detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(len(y_true), 1)
    return avg_loss, np.asarray(y_true), np.asarray(y_pred)


def metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=np.arange(len(CLASSES)),
        average="macro",
        zero_division=0,
    )
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(CLASSES)),
    )

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
    }


def main():
    train_csv = SPLIT_DIR / "train.csv"
    val_csv = SPLIT_DIR / "val.csv"
    test_csv = SPLIT_DIR / "test.csv"

    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    train_ds = ShardedSeismicDataset(train_csv)
    val_ds = ShardedSeismicDataset(val_csv)
    test_ds = ShardedSeismicDataset(test_csv)

    print(f"Train: {len(train_ds)}")
    print(f"Val:   {len(val_ds)}")
    print(f"Test:  {len(test_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = SeismicCNN1D(len(CLASSES)).to(DEVICE)

    weights = class_weights(train_df)
    print("Class weights:")
    for name, value in zip(CLASSES, weights.detach().cpu().numpy()):
        print(f"  {name}: {value:.4f}")

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
    )

    best_score = -1.0
    best_path = MODEL_DIR / "seismic_cnn_v08_best.pth"
    history = []

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_true, train_pred = run_epoch(
            model, train_loader, criterion, optimizer
        )
        val_loss, val_true, val_pred = run_epoch(
            model, val_loader, criterion
        )

        train_m = metrics(train_true, train_pred)
        val_m = metrics(val_true, val_pred)

        scheduler.step(val_m["macro_f1"])

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_m["accuracy"],
            "train_macro_f1": train_m["macro_f1"],
            "val_accuracy": val_m["accuracy"],
            "val_balanced_accuracy": val_m["balanced_accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_m['accuracy']:.3f} "
            f"train_f1={train_m['macro_f1']:.3f} | "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_m['accuracy']:.3f} "
            f"val_bal_acc={val_m['balanced_accuracy']:.3f} "
            f"val_f1={val_m['macro_f1']:.3f}"
        )

        if val_m["macro_f1"] > best_score:
            best_score = val_m["macro_f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": CLASSES,
                    "input_shape": [3, 2048],
                    "normalization": "per-axis median/IQR",
                    "best_val_macro_f1": best_score,
                },
                best_path,
            )

    # Final test using best checkpoint.
    checkpoint = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_true, test_pred = run_epoch(
        model, test_loader, criterion
    )
    test_m = metrics(test_true, test_pred)

    result = {
        "device": str(DEVICE),
        "test_loss": float(test_loss),
        **test_m,
        "classes": CLASSES,
        "checkpoint": str(best_path),
        "note": "Real SeisSavanna seismic-only baseline; 7-class balanced subset.",
    }

    (MODEL_DIR / "test_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (MODEL_DIR / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    print("\n=== REAL SEISMIC BASELINE TEST ===")
    print(f"Accuracy:          {test_m['accuracy']:.4f}")
    print(f"Balanced accuracy: {test_m['balanced_accuracy']:.4f}")
    print(f"Macro precision:   {test_m['macro_precision']:.4f}")
    print(f"Macro recall:      {test_m['macro_recall']:.4f}")
    print(f"Macro F1:          {test_m['macro_f1']:.4f}")

    print("\nConfusion matrix (rows=true, cols=pred):")
    print(np.asarray(test_m["confusion_matrix"]))

    print("\nClasses:")
    for i, c in enumerate(CLASSES):
        print(f"  {i}: {c}")

    print(f"\nBest checkpoint:\n{best_path}")


if __name__ == "__main__":
    main()
