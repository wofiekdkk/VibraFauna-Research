
"""
VibraFauna v1.1 — Seismic + Vision multimodal fusion.

Uses:
  - v0.9 seismic spectrogram CNN checkpoint
  - v1.0 vision CNN checkpoint
  - exact v0.7 split

Stage 1 fusion:
  pretrained encoders are frozen
  feature vectors are concatenated
  a small fusion MLP learns the joint decision

This gives a clean answer to:
  "Does adding seismic features improve over vision alone?"

Outputs:
  accuracy, balanced accuracy, macro precision/recall/F1,
  confusion matrix, and best fusion checkpoint.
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

SEISMIC_CKPT = PROJECT_ROOT / "models" / "real_seismic_spectrogram" / "spectrogram_cnn_v09_best.pth"
VISION_CKPT = PROJECT_ROOT / "models" / "real_vision" / "vision_cnn_v10_best.pth"

MODEL_DIR = PROJECT_ROOT / "models" / "multimodal_fusion"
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
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-3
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


def normalize_trace(x):
    x = np.asarray(x, dtype=np.float32)
    med = np.median(x, axis=1, keepdims=True)
    centered = x - med
    q75 = np.percentile(centered, 75, axis=1, keepdims=True)
    q25 = np.percentile(centered, 25, axis=1, keepdims=True)
    scale = (q75 - q25) / 1.349
    std = centered.std(axis=1, keepdims=True)
    scale = np.where(scale > 1e-6, scale, std + 1e-6)
    return centered / (scale + 1e-6)


def trace_to_spectrogram(x):
    x = normalize_trace(x)
    specs = []
    for axis in range(3):
        _, _, z = stft(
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
        mag = np.log1p(np.abs(z))
        mag = (mag - mag.mean()) / (mag.std() + 1e-6)
        specs.append(mag[:MAX_FREQ_BINS].astype(np.float32))
    return np.stack(specs, axis=0)


class PairedDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.labels = np.array(
            [CLASS_TO_ID[c] for c in self.df["class_name"]],
            dtype=np.int64,
        )

        self.seismic = {}
        self.images = {}
        for shard in self.df["shard"].unique():
            s = int(shard)
            sp = DATA_DIR / f"seismic_{s:03d}.npy"
            ip = DATA_DIR / f"images_{s:03d}.npy"
            if not sp.exists() or not ip.exists():
                raise FileNotFoundError(f"Missing shard {s}: {sp} / {ip}")
            self.seismic[s] = np.load(sp, mmap_mode="r")
            self.images[s] = np.load(ip, mmap_mode="r")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        shard = int(row["shard"])
        pos = int(row["index_in_shard"])

        seismic = np.asarray(self.seismic[shard][pos], dtype=np.float32)
        seismic = torch.from_numpy(trace_to_spectrogram(seismic))

        image = np.asarray(self.images[shard][pos], dtype=np.float32)
        image = np.transpose(image, (2, 0, 1))
        image = image / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        image = (image - mean) / std
        image = torch.from_numpy(image)

        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return seismic, image, y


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


class SpectrogramEncoder(nn.Module):
    def __init__(self):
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

    def forward(self, x):
        return torch.flatten(self.features(x), 1)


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


class VisionEncoder(nn.Module):
    def __init__(self):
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

    def forward(self, x):
        return torch.flatten(self.features(x), 1)


class FusionNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(384, 192),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(192, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(96, num_classes),
        )

    def forward(self, seismic_feat, vision_feat):
        x = torch.cat([seismic_feat, vision_feat], dim=1)
        return self.fusion(x)


def load_encoder_weights(model, checkpoint_path, name):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"{name} checkpoint not found: {checkpoint_path}\n"
            "Train v0.9 and v1.0 first."
        )
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(
        ckpt["model_state_dict"],
        strict=False,
    )
    print(f"Loaded {name}: {checkpoint_path}")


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


@torch.no_grad()
def run_eval(seismic_encoder, vision_encoder, fusion, loader, criterion):
    seismic_encoder.eval()
    vision_encoder.eval()
    fusion.eval()

    total_loss = 0.0
    ys, ps = [], []

    for seismic, image, y in loader:
        seismic = seismic.to(DEVICE, non_blocking=True)
        image = image.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        sf = seismic_encoder(seismic)
        vf = vision_encoder(image)
        logits = fusion(sf, vf)
        loss = criterion(logits, y)

        total_loss += loss.item() * len(y)
        ys.extend(y.cpu().numpy())
        ps.extend(logits.argmax(1).cpu().numpy())

    ys = np.asarray(ys)
    ps = np.asarray(ps)
    loss = total_loss / max(len(ys), 1)

    prec, rec, f1, _ = precision_recall_fscore_support(
        ys,
        ps,
        labels=np.arange(len(CLASSES)),
        average="macro",
        zero_division=0,
    )
    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(ys, ps)),
        "balanced_accuracy": float(balanced_accuracy_score(ys, ps)),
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
    train_ds = PairedDataset(train_csv)
    val_ds = PairedDataset(val_csv)
    test_ds = PairedDataset(test_csv)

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

    seismic_encoder = SpectrogramEncoder().to(DEVICE)
    vision_encoder = VisionEncoder().to(DEVICE)

    load_encoder_weights(seismic_encoder, SEISMIC_CKPT, "seismic encoder")
    load_encoder_weights(vision_encoder, VISION_CKPT, "vision encoder")

    # Stage 1: freeze the pretrained encoders.
    for p in seismic_encoder.parameters():
        p.requires_grad = False
    for p in vision_encoder.parameters():
        p.requires_grad = False

    fusion = FusionNet(len(CLASSES)).to(DEVICE)

    weights = class_weights(train_df)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        fusion.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    best = -1.0
    best_path = MODEL_DIR / "fusion_v11_best.pth"
    history = []

    print("\n=== FUSION TRAINING (ENCODERS FROZEN) ===")
    for epoch in range(1, EPOCHS + 1):
        fusion.train()
        total_loss = 0.0
        ys, ps = [], []

        for seismic, image, y in train_loader:
            seismic = seismic.to(DEVICE, non_blocking=True)
            image = image.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                sf = seismic_encoder(seismic)
                vf = vision_encoder(image)

            logits = fusion(sf, vf)
            loss = criterion(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item() * len(y)
            ys.extend(y.detach().cpu().numpy())
            ps.extend(logits.argmax(1).detach().cpu().numpy())

        tr_loss = total_loss / len(ys)
        tr_f1 = precision_recall_fscore_support(
            ys, ps, labels=np.arange(len(CLASSES)),
            average="macro", zero_division=0
        )[2]

        va = run_eval(seismic_encoder, vision_encoder, fusion, val_loader, criterion)
        scheduler.step(va["macro_f1"])

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_macro_f1": float(tr_f1),
            "val_loss": va["loss"],
            "val_accuracy": va["accuracy"],
            "val_balanced_accuracy": va["balanced_accuracy"],
            "val_macro_f1": va["macro_f1"],
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={tr_loss:.4f} train_f1={tr_f1:.3f} | "
            f"val_loss={va['loss']:.4f} val_acc={va['accuracy']:.3f} "
            f"val_bal_acc={va['balanced_accuracy']:.3f} "
            f"val_f1={va['macro_f1']:.3f}"
        )

        if va["macro_f1"] > best:
            best = va["macro_f1"]
            torch.save({
                "fusion_state_dict": fusion.state_dict(),
                "classes": CLASSES,
                "seismic_checkpoint": str(SEISMIC_CKPT),
                "vision_checkpoint": str(VISION_CKPT),
                "frozen_encoders": True,
                "best_val_macro_f1": float(best),
            }, best_path)

    ckpt = torch.load(best_path, map_location=DEVICE)
    fusion.load_state_dict(ckpt["fusion_state_dict"])

    te = run_eval(
        seismic_encoder, vision_encoder, fusion, test_loader, criterion
    )
    cm = confusion_matrix(
        te["y_true"], te["y_pred"], labels=np.arange(len(CLASSES))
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
        "seismic_baseline": 0.4097,
        "vision_baseline": 0.7854,
        "note": "Stage-1 multimodal fusion with frozen encoders.",
    }

    (MODEL_DIR / "test_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (MODEL_DIR / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    print("\n=== REAL MULTIMODAL FUSION TEST ===")
    print(f"Accuracy:          {te['accuracy']:.4f}")
    print(f"Balanced accuracy: {te['balanced_accuracy']:.4f}")
    print(f"Macro precision:   {te['macro_precision']:.4f}")
    print(f"Macro recall:      {te['macro_recall']:.4f}")
    print(f"Macro F1:          {te['macro_f1']:.4f}")
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(cm)
    print(f"\nBest checkpoint:\n{best_path}")

    # Clear improvement summary.
    print("\n=== BASELINE COMPARISON ===")
    print("Seismic spectrogram Macro F1: 0.4097")
    print("Vision-only Macro F1:        0.7854")
    print(f"Fusion Macro F1:              {te['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
