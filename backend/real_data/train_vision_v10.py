
"""
VibraFauna v1.0 — Real camera vision baseline.

Uses the exact v0.7 train/val/test split and paired 128x128 RGB images
from SeisSavanna_sharded.

Model:
    Small ImageNet-style CNN -> 7-class classifier.

Purpose:
    Vision-only baseline before multimodal seismic+vision fusion.

Metrics:
    Accuracy, balanced accuracy, macro precision/recall/F1, confusion matrix.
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
MODEL_DIR = PROJECT_ROOT / "models" / "real_vision"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "HOMINIDAE", "ELEPHANTIDAE", "SUIDAE", "BOVIDAE",
    "GIRAFFIDAE", "EQUIDAE", "NUMIDIDAE",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

SEED = 42
BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def normalize_image(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32) / 255.0
    # ImageNet-like normalization for a simple pretrained-style convention.
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    x = (x - mean) / std
    return x


class ShardedImageDataset(Dataset):
    def __init__(self, csv_path: Path, train: bool = False):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.train = train
        self.labels = np.asarray(
            [CLASS_TO_ID[c] for c in self.df["class_name"]],
            dtype=np.int64,
        )

        self.shards = {}
        for shard in self.df["shard"].unique():
            path = DATA_DIR / f"images_{int(shard):03d}.npy"
            if not path.exists():
                raise FileNotFoundError(path)
            self.shards[int(shard)] = np.load(path, mmap_mode="r")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = np.asarray(
            self.shards[int(row["shard"])][int(row["index_in_shard"])],
            dtype=np.float32,
        )

        # HWC -> CHW
        image = np.transpose(image, (2, 0, 1))
        image = normalize_image(image)

        # Mild train-only augmentation; keeps the baseline simple.
        if self.train:
            if random.random() < 0.5:
                image = image[:, :, ::-1].copy()

            # Tiny brightness perturbation before normalization is omitted
            # because images are already normalized above.

        x = torch.from_numpy(image)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class VisionCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            nn.MaxPool2d(2),

            ConvBlock(32, 64),
            nn.MaxPool2d(2),

            ConvBlock(64, 128),
            nn.MaxPool2d(2),

            ConvBlock(128, 192),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(192, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(96, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def class_weights(train_df):
    counts = (
        train_df["class_name"]
        .value_counts()
        .reindex(CLASSES)
        .fillna(0)
        .values
    )
    counts = np.maximum(counts, 1)
    w = len(train_df) / (len(CLASSES) * counts.astype(np.float32))
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    ys, ps = [], []

    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = criterion(logits, y)

        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        total_loss += loss.item() * len(y)
        ys.extend(y.detach().cpu().numpy())
        ps.extend(logits.argmax(dim=1).detach().cpu().numpy())

    ys = np.asarray(ys)
    ps = np.asarray(ps)
    avg_loss = total_loss / max(len(ys), 1)

    acc = accuracy_score(ys, ps)
    bal = balanced_accuracy_score(ys, ps)
    prec, rec, f1, _ = precision_recall_fscore_support(
        ys, ps, labels=np.arange(len(CLASSES)),
        average="macro", zero_division=0,
    )

    return {
        "loss": float(avg_loss),
        "accuracy": float(acc),
        "balanced_accuracy": float(bal),
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
        "y_true": ys,
        "y_pred": ps,
    }


def main():
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_csv = SPLIT_DIR / "train.csv"
    val_csv = SPLIT_DIR / "val.csv"
    test_csv = SPLIT_DIR / "test.csv"

    train_df = pd.read_csv(train_csv)
    train_ds = ShardedImageDataset(train_csv, train=True)
    val_ds = ShardedImageDataset(val_csv, train=False)
    test_ds = ShardedImageDataset(test_csv, train=False)

    print(f"Train: {len(train_ds)}")
    print(f"Val:   {len(val_ds)}")
    print(f"Test:  {len(test_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    model = VisionCNN(len(CLASSES)).to(DEVICE)
    weights = class_weights(train_df)
    print("Class weights:")
    for c, w in zip(CLASSES, weights.cpu().numpy()):
        print(f"  {c}: {w:.4f}")

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    best = -1.0
    best_path = MODEL_DIR / "vision_cnn_v10_best.pth"
    history = []

    for epoch in range(1, EPOCHS + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer)
        va = run_epoch(model, val_loader, criterion)
        scheduler.step(va["macro_f1"])

        history.append({
            "epoch": epoch,
            "train_loss": tr["loss"],
            "val_loss": va["loss"],
            "train_accuracy": tr["accuracy"],
            "train_macro_f1": tr["macro_f1"],
            "val_accuracy": va["accuracy"],
            "val_balanced_accuracy": va["balanced_accuracy"],
            "val_macro_f1": va["macro_f1"],
            "lr": optimizer.param_groups[0]["lr"],
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={tr['loss']:.4f} train_acc={tr['accuracy']:.3f} train_f1={tr['macro_f1']:.3f} | "
            f"val_loss={va['loss']:.4f} val_acc={va['accuracy']:.3f} "
            f"val_bal_acc={va['balanced_accuracy']:.3f} val_f1={va['macro_f1']:.3f}"
        )

        if va["macro_f1"] > best:
            best = va["macro_f1"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "input_shape": [3, 128, 128],
                "best_val_macro_f1": float(best),
            }, best_path)

    ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    te = run_epoch(model, test_loader, criterion)

    cm = confusion_matrix(
        te["y_true"], te["y_pred"],
        labels=np.arange(len(CLASSES))
    )

    result = {
        "accuracy": te["accuracy"],
        "balanced_accuracy": te["balanced_accuracy"],
        "macro_precision": te["macro_precision"],
        "macro_recall": te["macro_recall"],
        "macro_f1": te["macro_f1"],
        "test_loss": te["loss"],
        "confusion_matrix": cm.tolist(),
        "classes": CLASSES,
        "checkpoint": str(best_path),
        "note": "Real SeisSavanna vision-only baseline using paired 128x128 RGB images.",
    }

    (MODEL_DIR / "test_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (MODEL_DIR / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    print("\n=== REAL VISION-ONLY BASELINE TEST ===")
    print(f"Accuracy:          {te['accuracy']:.4f}")
    print(f"Balanced accuracy: {te['balanced_accuracy']:.4f}")
    print(f"Macro precision:   {te['macro_precision']:.4f}")
    print(f"Macro recall:      {te['macro_recall']:.4f}")
    print(f"Macro F1:          {te['macro_f1']:.4f}")
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(cm)
    print(f"\nBest checkpoint:\n{best_path}")


if __name__ == "__main__":
    main()
