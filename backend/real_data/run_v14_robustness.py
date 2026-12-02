
"""
VibraFauna v1.4 — repeated group-aware robustness study.

Purpose
-------
Test whether the v1.3 multimodal improvement is stable across independent
group-aware train/validation/test splits.

For each repetition:
  * Use the same 7-class balanced selected_metadata.csv.
  * Build a fresh group-aware 70/15/15 split with StratifiedGroupKFold.
  * Train a fresh v1.3 fine-tuned gated-residual model from the v0.9/v1.0
    pretrained initialization.
  * Evaluate NORMAL (seismic + vision).
  * Evaluate VISION_ABLATION (seismic feature zeroed before fusion).
  * Compare Macro F1 and compute the paired gain:
        normal_f1 - vision_ablation_f1

This is deliberately a robustness experiment, not a replacement for the
original v0.7 fixed split.

IMPORTANT:
  - Groups use the same proxy as v0.7:
        group_id = seis_id + floor(source_trace_index / 200)
    This is an event-block proxy, not a verified true session/event ID.
  - FS_ASSUMED=204.8 is retained from v0.9/v1.3 and must be verified against
    the SeisSavanna documentation before physically calibrated frequency claims.
  - Three repetitions are a preliminary robustness study. More repetitions
    can be added once runtime is acceptable.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import stft
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import Dataset, DataLoader


PROJECT_ROOT = Path("D:/VibraFauna")
DATA_DIR = PROJECT_ROOT / "data/real/SeisSavanna_sharded"
SELECTED_METADATA = PROJECT_ROOT / "data/real/SeisSavanna_splits_v07/selected_metadata.csv"
OUTPUT_DIR = PROJECT_ROOT / "models/v14_robustness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEISMIC_CKPT = PROJECT_ROOT / "models/real_seismic_spectrogram/spectrogram_cnn_v09_best.pth"
VISION_CKPT = PROJECT_ROOT / "models/real_vision/vision_cnn_v10_best.pth"

CLASSES = [
    "HOMINIDAE", "ELEPHANTIDAE", "SUIDAE",
    "BOVIDAE", "GIRAFFIDAE", "EQUIDAE", "NUMIDIDAE"
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Runtime-conscious preliminary robustness study.
REPETITION_SEEDS = [11, 29, 47]
EPOCHS = 30
PATIENCE = 6
BATCH_SIZE = 32

ENCODER_LR = 1e-4
HEAD_LR = 8e-4
WEIGHT_DECAY = 1e-4

FS_ASSUMED = 204.8
N_PERSEG = 256
N_OVERLAP = 192
MAX_FREQ_BINS = 96


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_groups(df: pd.DataFrame) -> pd.Series:
    return (
        df["seis_id"].astype(str)
        + "_"
        + (df["source_trace_index"].astype(int) // 200).astype(str)
    )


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
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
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
            if not sp.exists():
                raise FileNotFoundError(sp)
            if not ip.exists():
                raise FileNotFoundError(ip)
            self.seismic[s] = np.load(sp, mmap_mode="r")
            self.images[s] = np.load(ip, mmap_mode="r")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        shard = int(row["shard"])
        pos = int(row["index_in_shard"])

        seismic = torch.from_numpy(
            trace_to_spectrogram(
                np.asarray(self.seismic[shard][pos], dtype=np.float32)
            )
        )

        image = (
            np.asarray(self.images[shard][pos], dtype=np.float32)
            .transpose(2, 0, 1) / 255.0
        )

        mean = np.array(
            [0.485, 0.456, 0.406], dtype=np.float32
        )[:, None, None]
        std = np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )[:, None, None]

        image = (image - mean) / std
        image = torch.from_numpy(image)

        return (
            seismic,
            image,
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class SpecBlock(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SpectrogramEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            SpecBlock(3, 32), nn.MaxPool2d(2),
            SpecBlock(32, 64), nn.MaxPool2d(2),
            SpecBlock(64, 128), nn.MaxPool2d(2),
            SpecBlock(128, 192),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x):
        return torch.flatten(self.features(x), 1)


class VisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            SpecBlock(3, 32), nn.MaxPool2d(2),
            SpecBlock(32, 64), nn.MaxPool2d(2),
            SpecBlock(64, 128), nn.MaxPool2d(2),
            SpecBlock(128, 192),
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
            hidden, hidden, bias=False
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

        weights = torch.softmax(
            self.gate(torch.cat([sf, vf], dim=1)), dim=1
        )

        gated = (
            weights[:, :1] * s
            + weights[:, 1:2] * v
        )

        fused = self.fused(gated) + self.vision_residual(v)
        return self.classifier(fused), weights


def load_baseline_weights(model, path: Path, name: str):
    ckpt = torch.load(path, map_location=DEVICE)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    print(f"Loaded {name}: {path}")


def load_checkpoint_models():
    s = SpectrogramEncoder().to(DEVICE)
    v = VisionEncoder().to(DEVICE)
    f = ResidualGatedFusion(NUM_CLASSES).to(DEVICE)

    load_baseline_weights(
        s, SEISMIC_CKPT, "seismic initialization"
    )
    load_baseline_weights(
        v, VISION_CKPT, "vision initialization"
    )

    return s, v, f


def class_weights(df):
    counts = (
        df["class_name"]
        .value_counts()
        .reindex(CLASSES)
        .fillna(0)
        .to_numpy(dtype=np.float32)
    )
    counts = np.maximum(counts, 1.0)
    w = len(df) / (NUM_CLASSES * counts)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def metrics(yt, yp):
    labels = np.arange(NUM_CLASSES)

    p, r, f, _ = precision_recall_fscore_support(
        yt,
        yp,
        labels=labels,
        average=None,
        zero_division=0,
    )

    present = np.isin(labels, np.unique(yt))

    return {
        "n": int(len(yt)),
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(
            r[present].mean()
        ),
        "macro_precision": float(
            p[present].mean()
        ),
        "macro_recall": float(
            r[present].mean()
        ),
        "macro_f1": float(
            f[present].mean()
        ),
    }


@torch.no_grad()
def evaluate(
    seismic_encoder,
    vision_encoder,
    fusion,
    loader,
    criterion,
    vision_ablation=False,
):
    seismic_encoder.eval()
    vision_encoder.eval()
    fusion.eval()

    ys, ps = [], []
    total_loss = 0.0
    n = 0

    for seismic, image, y in loader:
        seismic = seismic.to(
            DEVICE, non_blocking=True
        )
        image = image.to(
            DEVICE, non_blocking=True
        )
        y = y.to(
            DEVICE, non_blocking=True
        )

        sf = seismic_encoder(seismic)
        vf = vision_encoder(image)

        if vision_ablation:
            vf = torch.zeros_like(vf)

        logits, _ = fusion(sf, vf)

        loss = criterion(logits, y)
        total_loss += float(loss.item()) * len(y)
        n += len(y)

        ys.extend(
            y.cpu().numpy().tolist()
        )
        ps.extend(
            logits.argmax(1).cpu().numpy().tolist()
        )

    return (
        total_loss / max(n, 1),
        np.asarray(ys),
        np.asarray(ps),
    )


def make_split(df, seed, test_fold, val_fold):
    y = df["class_name"].map(CLASS_TO_ID).to_numpy()
    groups = make_groups(df).to_numpy()

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )

    folds = []
    dummy_x = np.zeros(len(df))

    for train_idx, test_idx in cv.split(
        dummy_x, y, groups
    ):
        folds.append(test_idx)

    test_idx = folds[test_fold]
    val_idx = folds[val_fold]

    selected = np.ones(len(df), dtype=bool)
    selected[test_idx] = False
    selected[val_idx] = False
    train_idx = np.flatnonzero(selected)

    # Safety: group disjointness.
    gtrain = set(groups[train_idx])
    gval = set(groups[val_idx])
    gtest = set(groups[test_idx])

    assert not (gtrain & gval)
    assert not (gtrain & gtest)
    assert not (gval & gtest)

    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
    )


def run_rep(rep_id, seed, selected_df):
    seed_everything(seed)

    # Rotate fold assignments across repetitions.
    test_fold = rep_id % 5
    val_fold = (test_fold + 1) % 5

    train_df, val_df, test_df = make_split(
        selected_df,
        seed=seed,
        test_fold=test_fold,
        val_fold=val_fold,
    )

    print(
        f"\n===== REPETITION {rep_id} "
        f"(seed={seed}) ====="
    )
    print(
        f"Train={len(train_df)} "
        f"Val={len(val_df)} "
        f"Test={len(test_df)}"
    )

    print("Test distribution:")
    print(
        test_df["class_name"]
        .value_counts()
        .reindex(CLASSES)
        .fillna(0)
        .astype(int)
        .to_string()
    )

    train_loader = DataLoader(
        PairedDataset(train_df),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        PairedDataset(val_df),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        PairedDataset(test_df),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    seismic_encoder, vision_encoder, fusion = (
        load_checkpoint_models()
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_df),
        label_smoothing=0.02,
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": seismic_encoder.parameters(),
                "lr": ENCODER_LR,
            },
            {
                "params": vision_encoder.parameters(),
                "lr": ENCODER_LR,
            },
            {
                "params": fusion.parameters(),
                "lr": HEAD_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    best = -1.0
    bad = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        seismic_encoder.train()
        vision_encoder.train()
        fusion.train()

        train_y = []
        train_p = []

        for seismic, image, y in train_loader:
            seismic = seismic.to(
                DEVICE, non_blocking=True
            )
            image = image.to(
                DEVICE, non_blocking=True
            )
            y = y.to(
                DEVICE, non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)

            sf = seismic_encoder(seismic)
            vf = vision_encoder(image)
            logits, _ = fusion(sf, vf)

            loss = criterion(logits, y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                list(seismic_encoder.parameters())
                + list(vision_encoder.parameters())
                + list(fusion.parameters()),
                2.0,
            )

            optimizer.step()

            train_y.extend(
                y.detach().cpu().numpy().tolist()
            )
            train_p.extend(
                logits.argmax(1)
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

        train_m = metrics(
            np.asarray(train_y),
            np.asarray(train_p),
        )

        _, vy, vp = evaluate(
            seismic_encoder,
            vision_encoder,
            fusion,
            val_loader,
            criterion,
        )

        val_m = metrics(vy, vp)
        scheduler.step(val_m["macro_f1"])

        print(
            f"rep={rep_id} "
            f"epoch={epoch:02d}/{EPOCHS} "
            f"train_f1={train_m['macro_f1']:.3f} "
            f"val_f1={val_m['macro_f1']:.3f}"
        )

        if val_m["macro_f1"] > best + 1e-5:
            best = val_m["macro_f1"]
            bad = 0
            best_state = {
                "seismic": {
                    k: v.detach().cpu().clone()
                    for k, v in seismic_encoder.state_dict().items()
                },
                "vision": {
                    k: v.detach().cpu().clone()
                    for k, v in vision_encoder.state_dict().items()
                },
                "fusion": {
                    k: v.detach().cpu().clone()
                    for k, v in fusion.state_dict().items()
                },
                "best_val_f1": float(best),
            }
        else:
            bad += 1
            if bad >= PATIENCE:
                print("Early stopping.")
                break

    # Restore best validation model.
    seismic_encoder.load_state_dict(
        best_state["seismic"]
    )
    vision_encoder.load_state_dict(
        best_state["vision"]
    )
    fusion.load_state_dict(
        best_state["fusion"]
    )

    _, ty, tp = evaluate(
        seismic_encoder,
        vision_encoder,
        fusion,
        test_loader,
        criterion,
        vision_ablation=False,
    )

    _, vya, vpa = evaluate(
        seismic_encoder,
        vision_encoder,
        fusion,
        test_loader,
        criterion,
        vision_ablation=True,
    )

    normal = metrics(ty, tp)
    vision_abl = metrics(vya, vpa)

    result = {
        "repetition": int(rep_id),
        "seed": int(seed),
        "test_fold": int(test_fold),
        "val_fold": int(val_fold),
        "sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "best_val_macro_f1": float(best_state["best_val_f1"]),
        "normal": normal,
        "vision_ablation": vision_abl,
        "fusion_gain_over_vision_ablation_f1": float(
            normal["macro_f1"]
            - vision_abl["macro_f1"]
        ),
        "train_classes": train_df["class_name"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict(),
        "val_classes": val_df["class_name"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict(),
        "test_classes": test_df["class_name"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict(),
    }

    out = OUTPUT_DIR / f"repetition_{rep_id:02d}.json"
    out.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(
        f"\nREP {rep_id} RESULT: "
        f"normal_f1={normal['macro_f1']:.4f} "
        f"vision_ablation_f1={vision_abl['macro_f1']:.4f} "
        f"gain={result['fusion_gain_over_vision_ablation_f1']:+.4f}"
    )

    return result


def aggregate(results):
    normal = np.array(
        [r["normal"]["macro_f1"] for r in results],
        dtype=float,
    )
    ablation = np.array(
        [r["vision_ablation"]["macro_f1"] for r in results],
        dtype=float,
    )
    gains = normal - ablation

    summary = {
        "repetitions": len(results),
        "normal_macro_f1_mean": float(normal.mean()),
        "normal_macro_f1_std": float(normal.std(ddof=1)) if len(normal) > 1 else 0.0,
        "vision_ablation_macro_f1_mean": float(ablation.mean()),
        "vision_ablation_macro_f1_std": float(ablation.std(ddof=1)) if len(ablation) > 1 else 0.0,
        "fusion_gain_f1_mean": float(gains.mean()),
        "fusion_gain_f1_std": float(gains.std(ddof=1)) if len(gains) > 1 else 0.0,
        "normal_f1_values": normal.tolist(),
        "vision_ablation_f1_values": ablation.tolist(),
        "gain_values": gains.tolist(),
        "interpretation": (
            "Positive fusion_gain_f1_mean means the multimodal model "
            "outperformed its matched vision-ablation on average across "
            "independent group-aware test splits."
        ),
    }

    if len(gains) >= 2:
        se = gains.std(ddof=1) / np.sqrt(len(gains))
        summary["paired_t_approx_95ci_low"] = float(
            gains.mean() - 4.303 * se
        )
        summary["paired_t_approx_95ci_high"] = float(
            gains.mean() + 4.303 * se
        )
        summary["ci_note"] = (
            "Approximate paired t interval with df=2 for the "
            "3-repetition preliminary study; treat as exploratory."
        )

    return summary


def main():
    if not SELECTED_METADATA.exists():
        raise FileNotFoundError(
            SELECTED_METADATA
        )

    selected = pd.read_csv(
        SELECTED_METADATA
    )

    required = {
        "class_name",
        "seis_id",
        "source_trace_index",
        "shard",
        "index_in_shard",
    }

    missing = required.difference(selected.columns)
    if missing:
        raise KeyError(
            f"selected_metadata.csv missing columns: {sorted(missing)}"
        )

    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print(
        f"Selected samples: {len(selected)}"
    )
    print(
        "Group count:",
        make_groups(selected).nunique(),
    )

    results = []

    for rep_id, seed in enumerate(
        REPETITION_SEEDS,
        start=1,
    ):
        result = run_rep(
            rep_id,
            seed,
            selected,
        )
        results.append(result)

        torch.cuda.empty_cache()

    summary = aggregate(results)

    summary_path = OUTPUT_DIR / "robustness_summary.json"
    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n========================================")
    print("VIBRAFAUNA V1.4 ROBUSTNESS SUMMARY")
    print("========================================")
    print(
        f"Normal mean Macro F1: "
        f"{summary['normal_macro_f1_mean']:.4f} "
        f"+/- {summary['normal_macro_f1_std']:.4f}"
    )
    print(
        f"Vision-ablation mean F1: "
        f"{summary['vision_ablation_macro_f1_mean']:.4f} "
        f"+/- {summary['vision_ablation_macro_f1_std']:.4f}"
    )
    print(
        f"Mean multimodal gain: "
        f"{summary['fusion_gain_f1_mean']:+.4f} "
        f"+/- {summary['fusion_gain_f1_std']:.4f}"
    )

    if "paired_t_approx_95ci_low" in summary:
        print(
            "Exploratory 95% paired-t CI for gain: "
            f"[{summary['paired_t_approx_95ci_low']:.4f}, "
            f"{summary['paired_t_approx_95ci_high']:.4f}]"
        )

    print(
        "\nSaved:",
        summary_path,
    )


if __name__ == "__main__":
    main()
