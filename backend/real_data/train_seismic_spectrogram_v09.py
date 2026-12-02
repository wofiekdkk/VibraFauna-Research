
"""
VibraFauna v0.9 — Real seismic spectrogram baseline.

Input:
    3-axis seismic traces, shape [3, 2048]
    v0.7 train/val/test CSVs

Representation:
    Per-axis normalization
    STFT magnitude for each axis
    log1p transform
    Per-axis standardization
    Stack 3 axes as image channels -> [3, F, T]

Model:
    Small 2D CNN / ResNet-style encoder

Why:
    v0.8 used a raw 1D CNN and achieved a real-data test macro-F1 of ~0.256.
    v0.9 tests whether explicit time-frequency structure improves the seismic
    baseline before we add camera fusion.

This remains a seismic-only baseline. It does not use camera images.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import stft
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
MODEL_DIR = PROJECT_ROOT / "models" / "real_seismic_spectrogram"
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
EPOCHS = 35
LR = 3e-4
WEIGHT_DECAY = 1e-4

FS_ASSUMED = 204.8
N_PERSEG = 256
N_OVERLAP = 192
MAX_FREQ_BINS = 96

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def normalize_trace(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).copy()
    med = np.median(x, axis=1, keepdims=True)
    centered = x - med
    q75 = np.percentile(centered, 75, axis=1, keepdims=True)
    q25 = np.percentile(centered, 25, axis=1, keepdims=True)
    scale = (q75 - q25) / 1.349
    std = centered.std(axis=1, keepdims=True)
    scale = np.where(scale > 1e-6, scale, std + 1e-6)
    return centered / (scale + 1e-6)


def trace_to_spectrogram(x: np.ndarray) -> np.ndarray:
    """
    Convert [3, 2048] seismic trace to [3, F, T].
    The dataset's exact sampling rate is not present in the cleaned variable
    metadata, so FS_ASSUMED is kept explicit and recorded in the checkpoint.
    Classification is based on normalized STFT structure.
    """
    x = normalize_trace(x)
    specs = []

    for axis in range(3):
        f, t, z = stft(
            x[axis],
            fs=FS_ASSUMED,
            window="hann",
            nperseg=N_PERSEG,
            noverlap=N_OVERLAP,
            nfft=N_PERSEG,
            detrend=False,
            boundary=None,
            padded=False,
        )
        mag = np.abs(z)
        mag = np.log1p(mag)

        # Per-axis standardization keeps the representation comparable.
        mag = (mag - mag.mean()) / (mag.std() + 1e-6)

        # Limit frequency bins for efficiency.
        mag = mag[:MAX_FREQ_BINS]
        specs.append(mag.astype(np.float32))

    out = np.stack(specs, axis=0)
    return out


class ShardedSpectrogramDataset(Dataset):
    def __init__(self, csv_path: Path):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.labels = np.asarray(
            [CLASS_TO_ID[c] for c in self.df["class_name"]],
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
        signal = np.asarray(
            self.shards[int(row["shard"])][int(row["index_in_shard"])],
            dtype=np.float32,
        )
        x = torch.from_numpy(trace_to_spectrogram(signal))
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


class SpecBlock(nn.Module):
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


class SpectrogramCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            SpecBlock(3, 32),
            nn.MaxPool2d(2),

            SpecBlock(32, 64),
            nn.MaxPool2d(2),

            SpecBlock(64, 128),
            nn.MaxPool2d(2),

            SpecBlock(128, 192),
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
    counts = train_df["class_name"].value_counts().reindex(CLASSES).fillna(0).values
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
        ps.extend(logits.argmax(1).detach().cpu().numpy())

    ys = np.asarray(ys)
    ps = np.asarray(ps)
    avg_loss = total_loss / max(len(ys), 1)

    acc = accuracy_score(ys, ps)
    bal = balanced_accuracy_score(ys, ps)
    prec, rec, f1, _ = precision_recall_fscore_support(
        ys, ps,
        labels=np.arange(len(CLASSES)),
        average="macro",
        zero_division=0,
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
    train_ds = ShardedSpectrogramDataset(train_csv)
    val_ds = ShardedSpectrogramDataset(val_csv)
    test_ds = ShardedSpectrogramDataset(test_csv)

    print(f"Train: {len(train_ds)}")
    print(f"Val:   {len(val_ds)}")
    print(f"Test:  {len(test_ds)}")

    sample_x, _ = train_ds[0]
    print(f"Spectrogram tensor shape: {tuple(sample_x.shape)}")
    print(f"Assumed sampling rate: {FS_ASSUMED} Hz")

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

    model = SpectrogramCNN(len(CLASSES)).to(DEVICE)

    weights = class_weights(train_df)
    print("Class weights:")
    for c, w in zip(CLASSES, weights.cpu().numpy()):
        print(f"  {c}: {w:.4f}")

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    best = -1
    best_path = MODEL_DIR / "spectrogram_cnn_v09_best.pth"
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
                "spectrogram_shape": list(sample_x.shape),
                "fs_assumed": FS_ASSUMED,
                "nperseg": N_PERSEG,
                "noverlap": N_OVERLAP,
                "max_freq_bins": MAX_FREQ_BINS,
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
        "note": "Real SeisSavanna seismic-only spectrogram baseline.",
    }

    (MODEL_DIR / "test_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (MODEL_DIR / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    print("\n=== REAL SEISMIC SPECTROGRAM BASELINE TEST ===")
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
