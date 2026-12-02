
"""
VibraFauna v1.5 — balanced repeated group-aware robustness study.

Main change from v1.4:
  v1.4 selected arbitrary folds from 5-fold StratifiedGroupKFold, which produced
  highly uneven test class counts.

  v1.5 uses 7-fold StratifiedGroupKFold (~14.3% per fold) and searches many
  random seeds + validation/test fold pairs to optimize:
    - test size near 15%
    - validation size near 15%
    - class balance in BOTH test and validation
    - minimum class support in test/validation
    - zero group overlap

The selected 7-class dataset remains the exact 1148-sample balanced subset.

For each repetition:
  1. Find a high-quality group-aware split.
  2. Train a fresh v1.3-style fine-tuned gated-residual model.
  3. Evaluate:
       NORMAL = seismic + vision
       VISION_ABLATION = seismic + zeroed vision feature
  4. Report matched Macro F1 gain.

This is a robustness experiment. The v0.7 group definition remains:
    group_id = seis_id + floor(source_trace_index / 200)
which is only an event-block proxy.

The 204.8 Hz sampling assumption is retained from v0.9/v1.3 and must be
verified against the official SeisSavanna documentation before frequency-based
physical claims in a paper.
"""

from __future__ import annotations

import json
import random
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import stft
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import Dataset, DataLoader


PROJECT_ROOT = Path("D:/VibraFauna")
DATA_DIR = PROJECT_ROOT / "data/real/SeisSavanna_sharded"
SELECTED_METADATA = PROJECT_ROOT / "data/real/SeisSavanna_splits_v07/selected_metadata.csv"
OUTPUT_DIR = PROJECT_ROOT / "models/v15_balanced_robustness"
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

# Preliminary robust study: 5 independent optimized repetitions.
REPETITION_SEEDS = [101, 211, 307, 419, 523]

N_SPLITS = 7
SEARCH_SEEDS = 250
TARGET_TEST_FRAC = 0.15
TARGET_VAL_FRAC = 0.15
MIN_CLASS_TEST = 18
MIN_CLASS_VAL = 18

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


def split_score(train_df, val_df, test_df):
    n = len(train_df) + len(val_df) + len(test_df)

    frac_penalty = (
        abs(len(test_df) / n - TARGET_TEST_FRAC)
        + abs(len(val_df) / n - TARGET_VAL_FRAC)
    )

    target_per_class_test = (
        len(test_df) / NUM_CLASSES
    )
    target_per_class_val = (
        len(val_df) / NUM_CLASSES
    )

    test_counts = (
        test_df["class_name"]
        .value_counts()
        .reindex(CLASSES)
        .fillna(0)
        .to_numpy(dtype=float)
    )

    val_counts = (
        val_df["class_name"]
        .value_counts()
        .reindex(CLASSES)
        .fillna(0)
        .to_numpy(dtype=float)
    )

    test_balance = (
        np.abs(
            test_counts - target_per_class_test
        ).mean()
        / max(target_per_class_test, 1.0)
    )

    val_balance = (
        np.abs(
            val_counts - target_per_class_val
        ).mean()
        / max(target_per_class_val, 1.0)
    )

    min_test_penalty = max(
        0,
        MIN_CLASS_TEST - test_counts.min()
    ) / max(MIN_CLASS_TEST, 1)

    min_val_penalty = max(
        0,
        MIN_CLASS_VAL - val_counts.min()
    ) / max(MIN_CLASS_VAL, 1)

    # Lower is better.
    return (
        10.0 * frac_penalty
        + 8.0 * test_balance
        + 8.0 * val_balance
        + 20.0 * min_test_penalty
        + 20.0 * min_val_penalty
    )


def find_balanced_split(df: pd.DataFrame, search_seed: int):
    y = df["class_name"].map(CLASS_TO_ID).to_numpy()
    groups = make_groups(df).to_numpy()

    best = None
    dummy_x = np.zeros(len(df))

    rng = np.random.default_rng(search_seed)
    candidate_seeds = rng.integers(
        1,
        2_000_000_000,
        size=SEARCH_SEEDS,
    )

    for sgkf_seed in candidate_seeds:
        cv = StratifiedGroupKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=int(sgkf_seed),
        )

        folds = []
        for _, idx in cv.split(
            dummy_x, y, groups
        ):
            folds.append(idx)

        for test_fold, val_fold in permutations(range(N_SPLITS), 2):
            test_idx = folds[test_fold]
            val_idx = folds[val_fold]

            train_mask = np.ones(
                len(df), dtype=bool
            )
            train_mask[test_idx] = False
            train_mask[val_idx] = False
            train_idx = np.flatnonzero(train_mask)

            train_df = df.iloc[train_idx]
            val_df = df.iloc[val_idx]
            test_df = df.iloc[test_idx]

            # Hard guards.
            if (
                test_df["class_name"].nunique()
                < NUM_CLASSES
                or val_df["class_name"].nunique()
                < NUM_CLASSES
            ):
                continue

            score = split_score(
                train_df,
                val_df,
                test_df,
            )

            candidate = {
                "score": float(score),
                "sgkf_seed": int(sgkf_seed),
                "test_fold": int(test_fold),
                "val_fold": int(val_fold),
                "train_idx": train_idx,
                "val_idx": val_idx,
                "test_idx": test_idx,
            }

            if best is None or score < best["score"]:
                best = candidate

    if best is None:
        raise RuntimeError(
            "Could not find a balanced group-aware split. "
            "Increase SEARCH_SEEDS or relax minimum class support."
        )

    train_df = df.iloc[
        best["train_idx"]
    ].reset_index(drop=True)

    val_df = df.iloc[
        best["val_idx"]
    ].reset_index(drop=True)

    test_df = df.iloc[
        best["test_idx"]
    ].reset_index(drop=True)

    groups_arr = groups
    gt = set(groups_arr[best["train_idx"]])
    gv = set(groups_arr[best["val_idx"]])
    gs = set(groups_arr[best["test_idx"]])

    assert not (gt & gv)
    assert not (gt & gs)
    assert not (gv & gs)

    return (
        train_df,
        val_df,
        test_df,
        best,
    )


def normalize_trace(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    med = np.median(
        x,
        axis=1,
        keepdims=True,
    )
    centered = x - med

    q75 = np.percentile(
        centered,
        75,
        axis=1,
        keepdims=True,
    )
    q25 = np.percentile(
        centered,
        25,
        axis=1,
        keepdims=True,
    )

    scale = (
        q75 - q25
    ) / 1.349

    std = centered.std(
        axis=1,
        keepdims=True,
    )

    scale = np.where(
        scale > 1e-6,
        scale,
        std + 1e-6,
    )

    return centered / (
        scale + 1e-6
    )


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

        mag = np.log1p(
            np.abs(z)
        )

        mag = (
            mag - mag.mean()
        ) / (
            mag.std() + 1e-6
        )

        specs.append(
            mag[:MAX_FREQ_BINS].astype(
                np.float32
            )
        )

    return np.stack(
        specs,
        axis=0,
    )


class PairedDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(
            drop=True
        )

        self.labels = np.array(
            [
                CLASS_TO_ID[c]
                for c in self.df["class_name"]
            ],
            dtype=np.int64,
        )

        self.seismic = {}
        self.images = {}

        for shard in self.df[
            "shard"
        ].unique():
            s = int(shard)

            sp = DATA_DIR / (
                f"seismic_{s:03d}.npy"
            )
            ip = DATA_DIR / (
                f"images_{s:03d}.npy"
            )

            if not sp.exists():
                raise FileNotFoundError(sp)
            if not ip.exists():
                raise FileNotFoundError(ip)

            self.seismic[s] = np.load(
                sp,
                mmap_mode="r",
            )
            self.images[s] = np.load(
                ip,
                mmap_mode="r",
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        shard = int(row["shard"])
        pos = int(
            row["index_in_shard"]
        )

        seismic = torch.from_numpy(
            trace_to_spectrogram(
                np.asarray(
                    self.seismic[shard][pos],
                    dtype=np.float32,
                )
            )
        )

        image = (
            np.asarray(
                self.images[shard][pos],
                dtype=np.float32,
            )
            .transpose(2, 0, 1)
            / 255.0
        )

        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32,
        )[:, None, None]

        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32,
        )[:, None, None]

        image = (
            image - mean
        ) / std

        return (
            torch.from_numpy(image),
            seismic,
            torch.tensor(
                self.labels[idx],
                dtype=torch.long,
            ),
        )


class SpecBlock(nn.Module):
    def __init__(self, a, b):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                a,
                b,
                3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                b,
                b,
                3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(b),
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
            nn.AdaptiveAvgPool2d(
                (1, 1)
            ),
        )

    def forward(self, x):
        return torch.flatten(
            self.features(x),
            1,
        )


class VisionEncoder(nn.Module):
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
            nn.AdaptiveAvgPool2d(
                (1, 1)
            ),
        )

    def forward(self, x):
        return torch.flatten(
            self.features(x),
            1,
        )


class ResidualGatedFusion(nn.Module):
    def __init__(
        self,
        num_classes,
        feat_dim=192,
        hidden=128,
    ):
        super().__init__()

        self.seis_proj = nn.Sequential(
            nn.Linear(
                feat_dim,
                hidden,
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),
        )

        self.vision_proj = nn.Sequential(
            nn.Linear(
                feat_dim,
                hidden,
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),
        )

        self.gate = nn.Sequential(
            nn.Linear(
                feat_dim * 2,
                hidden,
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(0.05),
            nn.Linear(
                hidden,
                2,
            ),
        )

        self.fused = nn.Sequential(
            nn.Linear(
                hidden,
                hidden,
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )

        self.vision_residual = nn.Linear(
            hidden,
            hidden,
            bias=False,
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                hidden,
                128,
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(
                128,
                num_classes,
            ),
        )

    def forward(
        self,
        sf,
        vf,
    ):
        s = self.seis_proj(sf)
        v = self.vision_proj(vf)

        weights = torch.softmax(
            self.gate(
                torch.cat(
                    [sf, vf],
                    dim=1,
                )
            ),
            dim=1,
        )

        gated = (
            weights[:, :1] * s
            + weights[:, 1:2] * v
        )

        fused = (
            self.fused(gated)
            + self.vision_residual(v)
        )

        return self.classifier(
            fused
        ), weights


def load_initialization():
    s = SpectrogramEncoder().to(
        DEVICE
    )
    v = VisionEncoder().to(
        DEVICE
    )
    f = ResidualGatedFusion(
        NUM_CLASSES
    ).to(DEVICE)

    s_ckpt = torch.load(
        SEISMIC_CKPT,
        map_location=DEVICE,
    )
    v_ckpt = torch.load(
        VISION_CKPT,
        map_location=DEVICE,
    )

    s.load_state_dict(
        s_ckpt.get(
            "model_state_dict",
            s_ckpt,
        ),
        strict=False,
    )

    v.load_state_dict(
        v_ckpt.get(
            "model_state_dict",
            v_ckpt,
        ),
        strict=False,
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

    counts = np.maximum(
        counts,
        1.0,
    )

    weights = (
        len(df)
        / (
            NUM_CLASSES * counts
        )
    )

    weights = weights / weights.mean()

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE,
    )


def metrics(y_true, y_pred):
    labels = np.arange(
        NUM_CLASSES
    )

    p, r, f, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )

    present = np.isin(
        labels,
        np.unique(y_true),
    )

    return {
        "n": int(len(y_true)),
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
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
    s,
    v,
    f,
    loader,
    criterion,
    vision_ablation=False,
):
    s.eval()
    v.eval()
    f.eval()

    ys, ps = [], []
    total_loss = 0.0
    n = 0

    for image, seismic, y in loader:
        image = image.to(
            DEVICE,
            non_blocking=True,
        )
        seismic = seismic.to(
            DEVICE,
            non_blocking=True,
        )
        y = y.to(
            DEVICE,
            non_blocking=True,
        )

        sf = s(seismic)
        vf = v(image)

        if vision_ablation:
            vf = torch.zeros_like(vf)

        logits, _ = f(
            sf,
            vf,
        )

        loss = criterion(
            logits,
            y,
        )

        total_loss += (
            float(loss.item())
            * len(y)
        )
        n += len(y)

        ys.extend(
            y.cpu()
            .numpy()
            .tolist()
        )

        ps.extend(
            logits.argmax(1)
            .cpu()
            .numpy()
            .tolist()
        )

    return (
        total_loss / max(n, 1),
        np.asarray(ys),
        np.asarray(ps),
    )


def train_one(
    train_df,
    val_df,
    test_df,
    rep_id,
    split_meta,
):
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

    s, v, f = load_initialization()

    criterion = nn.CrossEntropyLoss(
        weight=class_weights(
            train_df
        ),
        label_smoothing=0.02,
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": s.parameters(),
                "lr": ENCODER_LR,
            },
            {
                "params": v.parameters(),
                "lr": ENCODER_LR,
            },
            {
                "params": f.parameters(),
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

    for epoch in range(
        1,
        EPOCHS + 1,
    ):
        s.train()
        v.train()
        f.train()

        train_y = []
        train_p = []

        for image, seismic, y in train_loader:
            image = image.to(
                DEVICE,
                non_blocking=True,
            )
            seismic = seismic.to(
                DEVICE,
                non_blocking=True,
            )
            y = y.to(
                DEVICE,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            sf = s(seismic)
            vf = v(image)

            logits, _ = f(
                sf,
                vf,
            )

            loss = criterion(
                logits,
                y,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                list(
                    s.parameters()
                )
                + list(
                    v.parameters()
                )
                + list(
                    f.parameters()
                ),
                2.0,
            )

            optimizer.step()

            train_y.extend(
                y.detach()
                .cpu()
                .numpy()
                .tolist()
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
            s,
            v,
            f,
            val_loader,
            criterion,
        )

        val_m = metrics(
            vy,
            vp,
        )

        scheduler.step(
            val_m["macro_f1"]
        )

        print(
            f"rep={rep_id} "
            f"epoch={epoch:02d}/{EPOCHS} "
            f"train_f1={train_m['macro_f1']:.3f} "
            f"val_f1={val_m['macro_f1']:.3f}"
        )

        if (
            val_m["macro_f1"]
            > best + 1e-5
        ):
            best = val_m[
                "macro_f1"
            ]
            bad = 0

            best_state = {
                "s": {
                    k: val.detach()
                    .cpu()
                    .clone()
                    for k, val
                    in s.state_dict().items()
                },
                "v": {
                    k: val.detach()
                    .cpu()
                    .clone()
                    for k, val
                    in v.state_dict().items()
                },
                "f": {
                    k: val.detach()
                    .cpu()
                    .clone()
                    for k, val
                    in f.state_dict().items()
                },
                "best_val_f1": float(
                    best
                ),
            }

        else:
            bad += 1

            if bad >= PATIENCE:
                print(
                    "Early stopping."
                )
                break

    s.load_state_dict(
        best_state["s"]
    )
    v.load_state_dict(
        best_state["v"]
    )
    f.load_state_dict(
        best_state["f"]
    )

    _, ty, tp = evaluate(
        s,
        v,
        f,
        test_loader,
        criterion,
        vision_ablation=False,
    )

    _, ay, ap = evaluate(
        s,
        v,
        f,
        test_loader,
        criterion,
        vision_ablation=True,
    )

    normal = metrics(
        ty,
        tp,
    )

    ablation = metrics(
        ay,
        ap,
    )

    result = {
        "repetition": rep_id,
        "split": split_meta,
        "best_val_macro_f1": float(
            best_state["best_val_f1"]
        ),
        "normal": normal,
        "vision_ablation": ablation,
        "fusion_gain_over_vision_ablation_f1": float(
            normal["macro_f1"]
            - ablation["macro_f1"]
        ),
        "test_distribution": (
            test_df["class_name"]
            .value_counts()
            .reindex(CLASSES)
            .fillna(0)
            .astype(int)
            .to_dict()
        ),
        "val_distribution": (
            val_df["class_name"]
            .value_counts()
            .reindex(CLASSES)
            .fillna(0)
            .astype(int)
            .to_dict()
        ),
        "train_distribution": (
            train_df["class_name"]
            .value_counts()
            .reindex(CLASSES)
            .fillna(0)
            .astype(int)
            .to_dict()
        ),
    }

    return result


def main():
    if not SELECTED_METADATA.exists():
        raise FileNotFoundError(
            SELECTED_METADATA
        )

    selected = pd.read_csv(
        SELECTED_METADATA
    )

    print(
        "Device:",
        DEVICE,
    )

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    print(
        "Selected samples:",
        len(selected),
    )

    print(
        "Groups:",
        make_groups(
            selected
        ).nunique(),
    )

    results = []

    for rep_id, search_seed in enumerate(
        REPETITION_SEEDS,
        start=1,
    ):
        seed_everything(
            search_seed
        )

        print(
            f"\n===== V1.5 REPETITION "
            f"{rep_id} "
            f"(search_seed={search_seed}) ====="
        )

        train_df, val_df, test_df, split = (
            find_balanced_split(
                selected,
                search_seed,
            )
        )

        print(
            "Selected split:",
            {
                "score": round(
                    split["score"],
                    5,
                ),
                "sgkf_seed": split[
                    "sgkf_seed"
                ],
                "test_fold": split[
                    "test_fold"
                ],
                "val_fold": split[
                    "val_fold"
                ],
                "train": len(train_df),
                "val": len(val_df),
                "test": len(test_df),
            },
        )

        print(
            "Test distribution:"
        )
        print(
            test_df["class_name"]
            .value_counts()
            .reindex(CLASSES)
            .fillna(0)
            .astype(int)
            .to_string()
        )

        print(
            "Validation distribution:"
        )
        print(
            val_df["class_name"]
            .value_counts()
            .reindex(CLASSES)
            .fillna(0)
            .astype(int)
            .to_string()
        )

        split_meta = {
            "score": float(
                split["score"]
            ),
            "sgkf_seed": int(
                split["sgkf_seed"]
            ),
            "test_fold": int(
                split["test_fold"]
            ),
            "val_fold": int(
                split["val_fold"]
            ),
            "train_size": int(
                len(train_df)
            ),
            "val_size": int(
                len(val_df)
            ),
            "test_size": int(
                len(test_df)
            ),
            "test_fraction": float(
                len(test_df)
                / len(selected)
            ),
            "val_fraction": float(
                len(val_df)
                / len(selected)
            ),
        }

        result = train_one(
            train_df,
            val_df,
            test_df,
            rep_id,
            split_meta,
        )

        results.append(
            result
        )

        out = OUTPUT_DIR / (
            f"repetition_{rep_id:02d}.json"
        )

        out.write_text(
            json.dumps(
                result,
                indent=2,
            ),
            encoding="utf-8",
        )

        print(
            f"\nV1.5 REP {rep_id}: "
            f"normal_f1="
            f"{result['normal']['macro_f1']:.4f} "
            f"vision_ablation_f1="
            f"{result['vision_ablation']['macro_f1']:.4f} "
            f"gain="
            f"{result['fusion_gain_over_vision_ablation_f1']:+.4f}"
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    normal = np.array(
        [
            r["normal"]["macro_f1"]
            for r in results
        ],
        dtype=float,
    )

    ablation = np.array(
        [
            r["vision_ablation"][
                "macro_f1"
            ]
            for r in results
        ],
        dtype=float,
    )

    gains = normal - ablation

    summary = {
        "repetitions": len(
            results
        ),
        "normal_macro_f1_mean": float(
            normal.mean()
        ),
        "normal_macro_f1_std": float(
            normal.std(
                ddof=1
            )
        ),
        "vision_ablation_macro_f1_mean": float(
            ablation.mean()
        ),
        "vision_ablation_macro_f1_std": float(
            ablation.std(
                ddof=1
            )
        ),
        "fusion_gain_f1_mean": float(
            gains.mean()
        ),
        "fusion_gain_f1_std": float(
            gains.std(
                ddof=1
            )
        ),
        "normal_f1_values": normal.tolist(),
        "vision_ablation_f1_values": ablation.tolist(),
        "gain_values": gains.tolist(),
        "protocol": {
            "n_splits": N_SPLITS,
            "search_seeds_per_repetition": SEARCH_SEEDS,
            "target_test_fraction": TARGET_TEST_FRAC,
            "target_validation_fraction": TARGET_VAL_FRAC,
            "minimum_class_test": MIN_CLASS_TEST,
            "minimum_class_validation": MIN_CLASS_VAL,
        },
        "caveat": (
            "This remains exploratory until the group definition is validated "
            "against official SeisSavanna event/session metadata and enough "
            "independent repetitions are reported."
        ),
    }

    if len(gains) >= 2:
        se = gains.std(
            ddof=1
        ) / np.sqrt(
            len(gains)
        )

        # 95% t critical for df=4.
        tcrit = 2.776445
        summary[
            "paired_t_approx_95ci_low"
        ] = float(
            gains.mean()
            - tcrit * se
        )
        summary[
            "paired_t_approx_95ci_high"
        ] = float(
            gains.mean()
            + tcrit * se
        )

    summary_path = (
        OUTPUT_DIR
        / "robustness_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n========================================"
    )
    print(
        "VIBRAFAUNA V1.5 BALANCED ROBUSTNESS SUMMARY"
    )
    print(
        "========================================"
    )

    print(
        f"Normal mean Macro F1: "
        f"{summary['normal_macro_f1_mean']:.4f} "
        f"+/- "
        f"{summary['normal_macro_f1_std']:.4f}"
    )

    print(
        f"Vision-ablation mean F1: "
        f"{summary['vision_ablation_macro_f1_mean']:.4f} "
        f"+/- "
        f"{summary['vision_ablation_macro_f1_std']:.4f}"
    )

    print(
        f"Mean multimodal gain: "
        f"{summary['fusion_gain_f1_mean']:+.4f} "
        f"+/- "
        f"{summary['fusion_gain_f1_std']:.4f}"
    )

    if (
        "paired_t_approx_95ci_low"
        in summary
    ):
        print(
            "Exploratory 95% paired-t CI: "
            f"["
            f"{summary['paired_t_approx_95ci_low']:.4f}, "
            f"{summary['paired_t_approx_95ci_high']:.4f}"
            f"]"
        )

    print(
        "\nSaved:",
        summary_path,
    )


if __name__ == "__main__":
    main()
