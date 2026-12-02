
"""
VibraFauna v1.3 — CORRECT modality ablation

Evaluates the exact trained v1.3 checkpoint under:
  1) normal       = seismic + vision
  2) seismic_only = seismic + blank/zero vision
  3) vision_only  = blank/zero seismic + vision

IMPORTANT:
- Matches the exact v1.3 architecture/checkpoint structure.
- Loads seismic_state_dict, vision_state_dict, fusion_state_dict separately.
- Uses the real shard filenames: seismic_XXX.npy and images_XXX.npy.
- Uses the exact v1.3 spectrogram and image preprocessing.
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


PROJECT_ROOT = Path("D:/VibraFauna")
DATA_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_sharded"
SPLIT_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_splits_v07"
MODEL_DIR = PROJECT_ROOT / "models" / "multimodal_fusion_v13_ablation"
MODEL_PATH = PROJECT_ROOT / "models" / "multimodal_fusion_v13" / "fusion_v13_finetuned_residual_best.pth"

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
NUM_CLASSES = len(CLASSES)

BATCH_SIZE = 32
FS_ASSUMED = 204.8
N_PERSEG = 256
N_OVERLAP = 192
MAX_FREQ_BINS = 96

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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

        self.labels = np.array(
            [CLASS_TO_ID[c] for c in self.df["class_name"]],
            dtype=np.int64,
        )

        self.distances = self.df["distance_m"].to_numpy(dtype=np.float32)

        self.seismic = {}
        self.images = {}

        for shard in self.df["shard"].unique():
            s = int(shard)

            seismic_path = DATA_DIR / f"seismic_{s:03d}.npy"
            image_path = DATA_DIR / f"images_{s:03d}.npy"

            if not seismic_path.exists():
                raise FileNotFoundError(f"Missing seismic shard: {seismic_path}")
            if not image_path.exists():
                raise FileNotFoundError(f"Missing image shard: {image_path}")

            self.seismic[s] = np.load(seismic_path, mmap_mode="r")
            self.images[s] = np.load(image_path, mmap_mode="r")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        shard = int(row["shard"])
        pos = int(row["index_in_shard"])

        raw_seismic = np.asarray(
            self.seismic[shard][pos],
            dtype=np.float32,
        )

        seismic = torch.from_numpy(trace_to_spectrogram(raw_seismic))

        image = np.asarray(
            self.images[shard][pos],
            dtype=np.float32,
        ).transpose(2, 0, 1) / 255.0

        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32,
        )[:, None, None]

        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32,
        )[:, None, None]

        image = torch.from_numpy((image - mean) / std)

        return (
            seismic,
            image,
            torch.tensor(self.labels[idx], dtype=torch.long),
            torch.tensor(self.distances[idx], dtype=torch.float32),
        )


class SpecBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_ch,
                out_ch,
                3,
                padding=1,
                bias=False,
            ),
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
            nn.Conv2d(
                in_ch,
                out_ch,
                3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_ch,
                out_ch,
                3,
                padding=1,
                bias=False,
            ),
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


class ResidualGatedFusion(nn.Module):
    def __init__(self, num_classes, feat_dim=192, hidden=128):
        super().__init__()

        self.seis_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),
        )

        self.vision_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),
        )

        self.gate = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.05),
            nn.Linear(hidden, 2),
        )

        self.fused = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )

        self.vision_residual = nn.Linear(
            hidden,
            hidden,
            bias=False,
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, sf, vf):
        s = self.seis_proj(sf)
        v = self.vision_proj(vf)

        w = torch.softmax(
            self.gate(torch.cat([sf, vf], dim=1)),
            dim=1,
        )

        gated = (
            w[:, :1] * s
            + w[:, 1:2] * v
        )

        fused = self.fused(gated) + self.vision_residual(v)

        return self.classifier(fused), w


def load_v13_checkpoint():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"v1.3 checkpoint not found: {MODEL_PATH}"
        )

    ckpt = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

    expected = {
        "seismic_state_dict",
        "vision_state_dict",
        "fusion_state_dict",
    }

    missing_keys = expected.difference(ckpt.keys())
    if missing_keys:
        raise KeyError(
            f"Checkpoint is missing expected sections: {sorted(missing_keys)}"
        )

    seismic_encoder = SpectrogramEncoder().to(DEVICE)
    vision_encoder = VisionEncoder().to(DEVICE)
    fusion = ResidualGatedFusion(NUM_CLASSES).to(DEVICE)

    seismic_encoder.load_state_dict(
        ckpt["seismic_state_dict"],
        strict=True,
    )

    vision_encoder.load_state_dict(
        ckpt["vision_state_dict"],
        strict=True,
    )

    fusion.load_state_dict(
        ckpt["fusion_state_dict"],
        strict=True,
    )

    seismic_encoder.eval()
    vision_encoder.eval()
    fusion.eval()

    print("\n=== V1.3 CHECKPOINT LOADED ===")
    print("Checkpoint:", MODEL_PATH)
    print("Fusion type:", ckpt.get("fusion_type"))
    print("Best validation Macro F1:", ckpt.get("best_val_macro_f1"))
    print("Checkpoint structure: OK")

    return seismic_encoder, vision_encoder, fusion


def safe_metrics(y_true, y_pred, gate):
    labels = list(range(NUM_CLASSES))

    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    return {
        "n": int(len(y_true)),
        "accuracy": float(acc),
        "balanced_accuracy": float(bal),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "mean_seismic_gate": float(gate[:, 0].mean()),
        "mean_vision_gate": float(gate[:, 1].mean()),
    }


def distance_metrics(
    y_true,
    y_pred,
    distances,
    gate,
):
    out = {}

    masks = {
        "11-50m": (
            distances >= 11
        ) & (
            distances <= 50
        ),
        ">50-100m": (
            distances > 50
        ) & (
            distances <= 100
        ),
        ">100-150m": (
            distances > 100
        ) & (
            distances <= 150
        ),
    }

    labels = list(range(NUM_CLASSES))

    for name, mask in masks.items():
        idx = np.flatnonzero(mask)

        if len(idx) == 0:
            out[name] = {
                "n": 0,
            }
            continue

        yt = y_true[idx]
        yp = y_pred[idx]
        gg = gate[idx]

        precision, recall, f1, _ = precision_recall_fscore_support(
            yt,
            yp,
            labels=labels,
            average="macro",
            zero_division=0,
        )

        out[name] = {
            "n": int(len(idx)),
            "accuracy": float(
                accuracy_score(yt, yp)
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(yt, yp)
            ),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(f1),
            "mean_seismic_gate": float(gg[:, 0].mean()),
            "mean_vision_gate": float(gg[:, 1].mean()),
            "distance_min_m": float(distances[idx].min()),
            "distance_max_m": float(distances[idx].max()),
        }

    return out


def run_condition(
    condition,
    seismic_encoder,
    vision_encoder,
    fusion,
    loader,
):
    y_true = []
    y_pred = []
    distances = []
    gates = []

    with torch.no_grad():
        for seismic, image, y, d in loader:
            seismic = seismic.to(
                DEVICE,
                non_blocking=True,
            )
            image = image.to(
                DEVICE,
                non_blocking=True,
            )

            sf = seismic_encoder(seismic)
            vf = vision_encoder(image)

            if condition == "seismic_only":
                vf = torch.zeros_like(vf)

            elif condition == "vision_only":
                sf = torch.zeros_like(sf)

            elif condition != "normal":
                raise ValueError(
                    f"Unknown condition: {condition}"
                )

            logits, gate = fusion(sf, vf)

            pred = logits.argmax(dim=1)

            y_true.extend(y.cpu().numpy().tolist())
            y_pred.extend(pred.cpu().numpy().tolist())
            distances.extend(d.cpu().numpy().tolist())
            gates.append(gate.cpu().numpy())

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    distances = np.asarray(distances, dtype=np.float32)
    gates = np.concatenate(gates, axis=0)

    metrics = safe_metrics(
        y_true,
        y_pred,
        gates,
    )

    metrics["classes"] = CLASSES
    metrics["distance_bins"] = distance_metrics(
        y_true,
        y_pred,
        distances,
        gates,
    )

    print(f"\n=== {condition.upper()} ===")
    print(f"N:                 {metrics['n']}")
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Macro precision:   {metrics['macro_precision']:.4f}")
    print(f"Macro recall:      {metrics['macro_recall']:.4f}")
    print(f"Macro F1:          {metrics['macro_f1']:.4f}")
    print(
        "Mean gate:         "
        f"seismic={metrics['mean_seismic_gate']:.4f}, "
        f"vision={metrics['mean_vision_gate']:.4f}"
    )

    for name, b in metrics["distance_bins"].items():
        if b.get("n", 0):
            print(
                f"{name}: "
                f"n={b['n']} "
                f"acc={b['accuracy']:.3f} "
                f"bal_acc={b['balanced_accuracy']:.3f} "
                f"f1={b['macro_f1']:.3f} "
                f"gate(seis={b['mean_seismic_gate']:.3f}, "
                f"vision={b['mean_vision_gate']:.3f})"
            )

    print("Confusion matrix:")
    print(np.asarray(metrics["confusion_matrix"]))

    return metrics


def main():
    print("Device:", DEVICE)

    test_csv = SPLIT_DIR / "test.csv"
    if not test_csv.exists():
        raise FileNotFoundError(
            f"Missing test split: {test_csv}"
        )

    dataset = PairedDataset(test_csv)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    seismic_encoder, vision_encoder, fusion = load_v13_checkpoint()

    results = {}

    for condition in [
        "normal",
        "seismic_only",
        "vision_only",
    ]:
        results[condition] = run_condition(
            condition,
            seismic_encoder,
            vision_encoder,
            fusion,
            loader,
        )

    out_json = MODEL_DIR / "ablation_metrics.json"

    payload = {
        "checkpoint": str(MODEL_PATH),
        "conditions": results,
        "interpretation_note": (
            "normal uses both modalities; seismic_only zeroes the vision "
            "feature before fusion; vision_only zeroes the seismic feature."
        ),
    }

    out_json.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("\n=== KEY ABLATION COMPARISON ===")
    for name in ["normal", "seismic_only", "vision_only"]:
        print(
            f"{name:15s} "
            f"Macro F1 = {results[name]['macro_f1']:.4f}"
        )

    print("\nSaved:", out_json)


if __name__ == "__main__":
    main()
