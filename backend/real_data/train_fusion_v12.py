"""
VibraFauna v1.2 — Adaptive gated multimodal fusion + distance-binned evaluation.

Inputs:
  - v0.9 seismic spectrogram encoder checkpoint
  - v1.0 vision encoder checkpoint
  - exact v0.7 paired train/val/test split

Stage 1 (recommended first run):
  pretrained encoders are frozen
  modality features are projected to a common space
  a learned softmax gate assigns per-sample weights to seismic/vision
  gated features are fused and classified

Distance evaluation bins:
  11–50 m, >50–100 m, >100–150 m

Outputs:
  - best gated-fusion checkpoint
  - overall test metrics + confusion matrix
  - distance-binned metrics
  - mean gate weights by distance bin and overall
  - per-sample test predictions CSV
  - training history JSON

Important:
  FS_ASSUMED=204.8 is retained from v0.9/v1.1. Verify this value against
  SeisSavanna documentation before making physically calibrated frequency claims.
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
MODEL_DIR = PROJECT_ROOT / "models" / "multimodal_fusion_v12"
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
EPOCHS = 35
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


def normalize_trace(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    med = np.median(x, axis=1, keepdims=True)
    centered = x - med
    q75 = np.percentile(centered, 75, axis=1, keepdims=True)
    q25 = np.percentile(centered, 25, axis=1, keepdims=True)
    scale = (q75 - q25) / 1.349
    std = centered.std(axis=1, keepdims=True)
    scale = np.where(scale > 1e-6, scale, std + 1e-6)
    return centered / (scale + 1e-6)


def trace_to_spectrogram(x: np.ndarray) -> np.ndarray:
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
    def __init__(self, csv_path: Path):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.labels = np.array([CLASS_TO_ID[c] for c in self.df["class_name"]], dtype=np.int64)
        self.distances = self.df["distance_m"].to_numpy(dtype=np.float32)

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
        image = np.transpose(image, (2, 0, 1)) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        image = torch.from_numpy((image - mean) / std)

        y = torch.tensor(self.labels[idx], dtype=torch.long)
        d = torch.tensor(self.distances[idx], dtype=torch.float32)
        return seismic, image, y, d


class SpecBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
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
    def __init__(self, in_ch: int, out_ch: int):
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


class GatedFusionNet(nn.Module):
    """Learn one seismic/vision weight pair for each sample."""

    def __init__(self, num_classes: int, feat_dim: int = 192, hidden: int = 128):
        super().__init__()
        self.seis_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )
        self.vision_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(hidden, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, seismic_feat, vision_feat):
        s = self.seis_proj(seismic_feat)
        v = self.vision_proj(vision_feat)
        gate_logits = self.gate(torch.cat([seismic_feat, vision_feat], dim=1))
        weights = torch.softmax(gate_logits, dim=1)
        fused = weights[:, 0:1] * s + weights[:, 1:2] * v
        logits = self.classifier(fused)
        return logits, weights


def load_encoder_weights(model, checkpoint_path: Path, name: str):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"{name} checkpoint not found: {checkpoint_path}\n"
            "Train v0.9 and v1.0 first."
        )
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(f"Loaded {name}: {checkpoint_path}")


def class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    counts = (
        train_df["class_name"].value_counts().reindex(CLASSES).fillna(0).values
    )
    counts = np.maximum(counts, 1)
    w = len(train_df) / (len(CLASSES) * counts.astype(np.float32))
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def metrics_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=np.arange(len(CLASSES)),
        average="macro",
        zero_division=0,
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
    }


def distance_bin(distance_m: float) -> str:
    if distance_m <= 50.0:
        return "11-50m"
    if distance_m <= 100.0:
        return ">50-100m"
    return ">100-150m"


@torch.no_grad()
def evaluate(seismic_encoder, vision_encoder, fusion, loader, criterion):
    seismic_encoder.eval()
    vision_encoder.eval()
    fusion.eval()

    total_loss = 0.0
    n_total = 0
    ys, ps, ds, ws = [], [], [], []

    for seismic, image, y, d in loader:
        seismic = seismic.to(DEVICE, non_blocking=True)
        image = image.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        sf = seismic_encoder(seismic)
        vf = vision_encoder(image)
        logits, weights = fusion(sf, vf)
        loss = criterion(logits, y)

        total_loss += loss.item() * len(y)
        n_total += len(y)
        ys.extend(y.cpu().numpy())
        ps.extend(logits.argmax(1).cpu().numpy())
        ds.extend(d.numpy())
        ws.extend(weights.cpu().numpy())

    return {
        "loss": total_loss / max(n_total, 1),
        "y_true": np.asarray(ys),
        "y_pred": np.asarray(ps),
        "distance_m": np.asarray(ds),
        "gate_weights": np.asarray(ws),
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

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                               pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
                             pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
                             pin_memory=torch.cuda.is_available())

    seismic_encoder = SpectrogramEncoder().to(DEVICE)
    vision_encoder = VisionEncoder().to(DEVICE)
    load_encoder_weights(seismic_encoder, SEISMIC_CKPT, "seismic encoder")
    load_encoder_weights(vision_encoder, VISION_CKPT, "vision encoder")

    # First v1.2 experiment: keep the strong pretrained representations frozen.
    for p in seismic_encoder.parameters():
        p.requires_grad = False
    for p in vision_encoder.parameters():
        p.requires_grad = False

    fusion = GatedFusionNet(len(CLASSES)).to(DEVICE)
    weights = class_weights(train_df)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    best = -1.0
    best_path = MODEL_DIR / "fusion_v12_gated_best.pth"
    history = []

    print("\n=== V1.2 GATED FUSION TRAINING (ENCODERS FROZEN) ===")
    for epoch in range(1, EPOCHS + 1):
        fusion.train()
        total_loss = 0.0
        ys, ps = [], []

        for seismic, image, y, _ in train_loader:
            seismic = seismic.to(DEVICE, non_blocking=True)
            image = image.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                sf = seismic_encoder(seismic)
                vf = vision_encoder(image)

            logits, _ = fusion(sf, vf)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item() * len(y)
            ys.extend(y.detach().cpu().numpy())
            ps.extend(logits.argmax(1).detach().cpu().numpy())

        tr_loss = total_loss / max(len(ys), 1)
        tr_metrics = metrics_from_arrays(np.asarray(ys), np.asarray(ps))
        va = evaluate(seismic_encoder, vision_encoder, fusion, val_loader, criterion)
        va_metrics = metrics_from_arrays(va["y_true"], va["y_pred"])
        scheduler.step(va_metrics["macro_f1"])

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_macro_f1": tr_metrics["macro_f1"],
            "val_loss": float(va["loss"]),
            **{f"val_{k}": v for k, v in va_metrics.items() if k != "n"},
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | train_loss={tr_loss:.4f} "
            f"train_f1={tr_metrics['macro_f1']:.3f} | "
            f"val_acc={va_metrics['accuracy']:.3f} "
            f"val_bal_acc={va_metrics['balanced_accuracy']:.3f} "
            f"val_f1={va_metrics['macro_f1']:.3f}"
        )

        if va_metrics["macro_f1"] > best:
            best = va_metrics["macro_f1"]
            torch.save({
                "fusion_state_dict": fusion.state_dict(),
                "classes": CLASSES,
                "seismic_checkpoint": str(SEISMIC_CKPT),
                "vision_checkpoint": str(VISION_CKPT),
                "frozen_encoders": True,
                "fusion_type": "adaptive_gated_softmax",
                "best_val_macro_f1": float(best),
            }, best_path)

    ckpt = torch.load(best_path, map_location=DEVICE)
    fusion.load_state_dict(ckpt["fusion_state_dict"])
    te = evaluate(seismic_encoder, vision_encoder, fusion, test_loader, criterion)

    overall = metrics_from_arrays(te["y_true"], te["y_pred"])
    cm = confusion_matrix(te["y_true"], te["y_pred"], labels=np.arange(len(CLASSES)))

    bins = {}
    distance_values = te["distance_m"]
    for name in ["11-50m", ">50-100m", ">100-150m"]:
        if name == "11-50m":
            mask = distance_values <= 50.0
        elif name == ">50-100m":
            mask = (distance_values > 50.0) & (distance_values <= 100.0)
        else:
            mask = distance_values > 100.0

        if mask.any():
            bm = metrics_from_arrays(te["y_true"][mask], te["y_pred"][mask])
            gate_mean = te["gate_weights"][mask].mean(axis=0)
            bins[name] = {
                **bm,
                "distance_min_m": float(distance_values[mask].min()),
                "distance_max_m": float(distance_values[mask].max()),
                "mean_seismic_gate": float(gate_mean[0]),
                "mean_vision_gate": float(gate_mean[1]),
            }
        else:
            bins[name] = {"n": 0}

    overall_gate = te["gate_weights"].mean(axis=0)
    result = {
        **overall,
        "test_loss": float(te["loss"]),
        "classes": CLASSES,
        "confusion_matrix": cm.tolist(),
        "checkpoint": str(best_path),
        "fusion_type": "adaptive_gated_softmax",
        "frozen_encoders": True,
        "overall_mean_seismic_gate": float(overall_gate[0]),
        "overall_mean_vision_gate": float(overall_gate[1]),
        "distance_bins": bins,
        "baselines": {
            "seismic_spectrogram_macro_f1": 0.4097,
            "vision_only_macro_f1": 0.7854,
            "v11_naive_fusion_macro_f1": 0.7093,
        },
        "note": "v1.2 learns per-sample seismic/vision weights with a softmax gate; distance bins use the split metadata distance_m.",
    }

    pred_df = test_ds.df.copy()
    pred_df["true_id"] = te["y_true"]
    pred_df["pred_id"] = te["y_pred"]
    pred_df["pred_class"] = [CLASSES[i] for i in te["y_pred"]]
    pred_df["seismic_gate"] = te["gate_weights"][:, 0]
    pred_df["vision_gate"] = te["gate_weights"][:, 1]
    pred_df["distance_bin"] = [distance_bin(x) for x in te["distance_m"]]

    (MODEL_DIR / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (MODEL_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    pred_df.to_csv(MODEL_DIR / "test_predictions_with_gates.csv", index=False)

    print("\n=== REAL MULTIMODAL V1.2 TEST ===")
    print(f"Accuracy:          {overall['accuracy']:.4f}")
    print(f"Balanced accuracy: {overall['balanced_accuracy']:.4f}")
    print(f"Macro precision:   {overall['macro_precision']:.4f}")
    print(f"Macro recall:      {overall['macro_recall']:.4f}")
    print(f"Macro F1:          {overall['macro_f1']:.4f}")
    print(f"Mean seismic gate: {overall_gate[0]:.4f}")
    print(f"Mean vision gate:  {overall_gate[1]:.4f}")

    print("\nDistance-binned evaluation:")
    for name, b in bins.items():
        if b.get("n", 0) == 0:
            print(f"{name}: n=0")
        else:
            print(
                f"{name}: n={b['n']} acc={b['accuracy']:.3f} "
                f"bal_acc={b['balanced_accuracy']:.3f} f1={b['macro_f1']:.3f} "
                f"gate(seis={b['mean_seismic_gate']:.3f}, vision={b['mean_vision_gate']:.3f})"
            )

    print("\nConfusion matrix (rows=true, cols=pred):")
    print(cm)

    print("\n=== BASELINE COMPARISON ===")
    print("Seismic spectrogram Macro F1: 0.4097")
    print("Vision-only Macro F1:        0.7854")
    print("Naive fusion v1.1 Macro F1:  0.7093")
    print(f"Gated fusion v1.2 Macro F1:   {overall['macro_f1']:.4f}")
    print(f"\nBest checkpoint:\n{best_path}")
    print(f"Predictions:\n{MODEL_DIR / 'test_predictions_with_gates.csv'}")


if __name__ == "__main__":
    main()
