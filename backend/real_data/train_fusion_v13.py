"""
VibraFauna v1.3 — Fine-tuned residual gated multimodal fusion.

Purpose:
  Improve on v1.2 by allowing both modality encoders to fine-tune while
  protecting the strong vision representation with a residual vision path.

Inputs:
  - v0.9 seismic spectrogram checkpoint
  - v1.0 vision checkpoint
  - exact v0.7 train/val/test split

Architecture:
  seismic -> encoder -> projection ----┐
                                       ├-> learned softmax gate -> fused
  vision  -> encoder -> projection ----┘                 + vision residual
                                                          -> classifier

Training:
  - encoders fine-tuned with a small LR
  - fusion/gate/classifier use a larger LR
  - class-weighted cross entropy
  - best checkpoint selected by validation Macro F1

Distance bins:
  11-50m, >50-100m, >100-150m

Important:
  FS_ASSUMED=204.8 is retained from v0.9/v1.1/v1.2. Verify it against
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
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_sharded"
SPLIT_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_splits_v07"
SEISMIC_CKPT = PROJECT_ROOT / "models" / "real_seismic_spectrogram" / "spectrogram_cnn_v09_best.pth"
VISION_CKPT = PROJECT_ROOT / "models" / "real_vision" / "vision_cnn_v10_best.pth"
MODEL_DIR = PROJECT_ROOT / "models" / "multimodal_fusion_v13"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["HOMINIDAE", "ELEPHANTIDAE", "SUIDAE", "BOVIDAE", "GIRAFFIDAE", "EQUIDAE", "NUMIDIDAE"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

SEED = 42
BATCH_SIZE = 32
EPOCHS = 45
ENCODER_LR = 1e-4
HEAD_LR = 8e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 10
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
            x[axis], fs=FS_ASSUMED, window="hann", nperseg=N_PERSEG,
            noverlap=N_OVERLAP, nfft=N_PERSEG, detrend=False,
            boundary=None, padded=False,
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
        self.seismic, self.images = {}, {}
        for shard in self.df["shard"].unique():
            s = int(shard)
            sp, ip = DATA_DIR / f"seismic_{s:03d}.npy", DATA_DIR / f"images_{s:03d}.npy"
            if not sp.exists() or not ip.exists():
                raise FileNotFoundError(f"Missing shard {s}: {sp} / {ip}")
            self.seismic[s] = np.load(sp, mmap_mode="r")
            self.images[s] = np.load(ip, mmap_mode="r")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        shard, pos = int(row["shard"]), int(row["index_in_shard"])
        seismic = torch.from_numpy(trace_to_spectrogram(np.asarray(self.seismic[shard][pos], dtype=np.float32)))
        image = np.asarray(self.images[shard][pos], dtype=np.float32).transpose(2, 0, 1) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        image = torch.from_numpy((image - mean) / std)
        return seismic, image, torch.tensor(self.labels[idx]), torch.tensor(self.distances[idx], dtype=torch.float32)


class SpecBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class SpectrogramEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            SpecBlock(3, 32), nn.MaxPool2d(2), SpecBlock(32, 64), nn.MaxPool2d(2),
            SpecBlock(64, 128), nn.MaxPool2d(2), SpecBlock(128, 192), nn.AdaptiveAvgPool2d((1, 1)),
        )
    def forward(self, x): return torch.flatten(self.features(x), 1)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class VisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32), nn.MaxPool2d(2), ConvBlock(32, 64), nn.MaxPool2d(2),
            ConvBlock(64, 128), nn.MaxPool2d(2), ConvBlock(128, 192), nn.AdaptiveAvgPool2d((1, 1)),
        )
    def forward(self, x): return torch.flatten(self.features(x), 1)


class ResidualGatedFusion(nn.Module):
    def __init__(self, num_classes, feat_dim=192, hidden=128):
        super().__init__()
        self.seis_proj = nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(0.10))
        self.vision_proj = nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(0.10))
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden), nn.ReLU(inplace=True), nn.Dropout(0.05), nn.Linear(hidden, 2)
        )
        self.fused = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Dropout(0.15)
        )
        self.vision_residual = nn.Linear(hidden, hidden, bias=False)
        self.classifier = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(inplace=True), nn.Dropout(0.20), nn.Linear(128, num_classes))

    def forward(self, sf, vf):
        s, v = self.seis_proj(sf), self.vision_proj(vf)
        w = torch.softmax(self.gate(torch.cat([sf, vf], dim=1)), dim=1)
        gated = w[:, :1] * s + w[:, 1:2] * v
        fused = self.fused(gated) + self.vision_residual(v)
        return self.classifier(fused), w


def load_encoder_weights(model, path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"{name} checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(f"Loaded {name}: {path}")


def class_weights(df):
    counts = df["class_name"].value_counts().reindex(CLASSES).fillna(0).values
    counts = np.maximum(counts, 1)
    w = len(df) / (NUM_CLASSES * counts.astype(np.float32))
    return torch.tensor(w / w.mean(), dtype=torch.float32, device=DEVICE)


def safe_metrics(y_true, y_pred):
    labels = np.arange(NUM_CLASSES)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    present = np.unique(y_true)
    present_mask = np.isin(labels, present)
    bal_acc = float(r[present_mask].mean()) if present_mask.any() else 0.0
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "balanced_accuracy": bal_acc if len(y_true) else None,
        "macro_precision": float(p[present_mask].mean()) if present_mask.any() else 0.0,
        "macro_recall": float(r[present_mask].mean()) if present_mask.any() else 0.0,
        "macro_f1": float(f1[present_mask].mean()) if present_mask.any() else 0.0,
        "present_classes": [CLASSES[i] for i in present.tolist()],
    }


@torch.no_grad()
def evaluate(seis_enc, vis_enc, fusion, loader, criterion):
    seis_enc.eval(); vis_enc.eval(); fusion.eval()
    loss_sum, n = 0.0, 0
    ys, ps, ds, ws = [], [], [], []
    for seismic, image, y, d in loader:
        seismic, image, y = seismic.to(DEVICE, non_blocking=True), image.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        sf, vf = seis_enc(seismic), vis_enc(image)
        logits, weights = fusion(sf, vf)
        loss = criterion(logits, y)
        loss_sum += loss.item() * len(y); n += len(y)
        ys.extend(y.cpu().numpy()); ps.extend(logits.argmax(1).cpu().numpy()); ds.extend(d.numpy()); ws.extend(weights.cpu().numpy())
    return {"loss": loss_sum / max(n, 1), "y_true": np.array(ys), "y_pred": np.array(ps), "distance_m": np.array(ds), "gate_weights": np.array(ws)}


def dist_bin(d):
    return "11-50m" if d <= 50 else (">50-100m" if d <= 100 else ">100-150m")


def main():
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available(): print(f"GPU: {torch.cuda.get_device_name(0)}")
    train_csv, val_csv, test_csv = SPLIT_DIR / "train.csv", SPLIT_DIR / "val.csv", SPLIT_DIR / "test.csv"
    train_df = pd.read_csv(train_csv)
    train_ds, val_ds, test_ds = PairedDataset(train_csv), PairedDataset(val_csv), PairedDataset(test_csv)
    kw = dict(batch_size=BATCH_SIZE, num_workers=0, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)

    seis_enc, vis_enc = SpectrogramEncoder().to(DEVICE), VisionEncoder().to(DEVICE)
    load_encoder_weights(seis_enc, SEISMIC_CKPT, "seismic encoder")
    load_encoder_weights(vis_enc, VISION_CKPT, "vision encoder")
    fusion = ResidualGatedFusion(NUM_CLASSES).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights(train_df), label_smoothing=0.02)
    optimizer = torch.optim.AdamW([
        {"params": seis_enc.parameters(), "lr": ENCODER_LR},
        {"params": vis_enc.parameters(), "lr": ENCODER_LR},
        {"params": fusion.parameters(), "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    best, bad = -1.0, 0
    best_path = MODEL_DIR / "fusion_v13_finetuned_residual_best.pth"
    history = []
    print("\n=== V1.3 FINE-TUNED RESIDUAL GATED FUSION ===")
    for epoch in range(1, EPOCHS + 1):
        seis_enc.train(); vis_enc.train(); fusion.train()
        total_loss, ys, ps = 0.0, [], []
        for seismic, image, y, _ in train_loader:
            seismic, image, y = seismic.to(DEVICE, non_blocking=True), image.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            sf, vf = seis_enc(seismic), vis_enc(image)
            logits, _ = fusion(sf, vf)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(seis_enc.parameters()) + list(vis_enc.parameters()) + list(fusion.parameters()), 2.0)
            optimizer.step()
            total_loss += loss.item() * len(y); ys.extend(y.detach().cpu().numpy()); ps.extend(logits.argmax(1).detach().cpu().numpy())
        tr = safe_metrics(np.array(ys), np.array(ps))
        va = evaluate(seis_enc, vis_enc, fusion, val_loader, criterion)
        vm = safe_metrics(va["y_true"], va["y_pred"])
        scheduler.step(vm["macro_f1"])
        row = {"epoch": epoch, "train_loss": total_loss / max(len(ys), 1), "train_macro_f1": tr["macro_f1"], "val_loss": va["loss"], "val_macro_f1": vm["macro_f1"], "val_accuracy": vm["accuracy"], "val_balanced_accuracy": vm["balanced_accuracy"]}
        history.append(row)
        lrs = [g["lr"] for g in optimizer.param_groups]
        print(f"Epoch {epoch:02d}/{EPOCHS} | train_loss={row['train_loss']:.4f} train_f1={tr['macro_f1']:.3f} | val_acc={vm['accuracy']:.3f} val_bal_acc={vm['balanced_accuracy']:.3f} val_f1={vm['macro_f1']:.3f} | lr_enc={lrs[0]:.2e} lr_head={lrs[2]:.2e}")
        if vm["macro_f1"] > best + 1e-5:
            best, bad = vm["macro_f1"], 0
            torch.save({"seismic_state_dict": seis_enc.state_dict(), "vision_state_dict": vis_enc.state_dict(), "fusion_state_dict": fusion.state_dict(), "classes": CLASSES, "best_val_macro_f1": float(best), "fusion_type": "finetuned_adaptive_gated_residual", "encoder_lr": ENCODER_LR, "head_lr": HEAD_LR}, best_path)
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"Early stopping after {PATIENCE} epochs without validation Macro F1 improvement.")
                break

    ckpt = torch.load(best_path, map_location=DEVICE)
    seis_enc.load_state_dict(ckpt["seismic_state_dict"]); vis_enc.load_state_dict(ckpt["vision_state_dict"]); fusion.load_state_dict(ckpt["fusion_state_dict"])
    te = evaluate(seis_enc, vis_enc, fusion, test_loader, criterion)
    overall = safe_metrics(te["y_true"], te["y_pred"])
    cm = confusion_matrix(te["y_true"], te["y_pred"], labels=np.arange(NUM_CLASSES))

    bins = {}
    for name in ["11-50m", ">50-100m", ">100-150m"]:
        if name == "11-50m": mask = te["distance_m"] <= 50
        elif name == ">50-100m": mask = (te["distance_m"] > 50) & (te["distance_m"] <= 100)
        else: mask = te["distance_m"] > 100
        if not mask.any(): bins[name] = {"n": 0}; continue
        bm = safe_metrics(te["y_true"][mask], te["y_pred"][mask]); gw = te["gate_weights"][mask].mean(0)
        bins[name] = {**bm, "distance_min_m": float(te["distance_m"][mask].min()), "distance_max_m": float(te["distance_m"][mask].max()), "mean_seismic_gate": float(gw[0]), "mean_vision_gate": float(gw[1])}

    gate = te["gate_weights"].mean(0)
    result = {
        **overall, "test_loss": float(te["loss"]), "classes": CLASSES, "confusion_matrix": cm.tolist(),
        "checkpoint": str(best_path), "fusion_type": "finetuned_adaptive_gated_residual",
        "frozen_encoders": False, "overall_mean_seismic_gate": float(gate[0]), "overall_mean_vision_gate": float(gate[1]),
        "distance_bins": bins,
        "baselines": {"seismic_spectrogram_macro_f1": 0.4097, "vision_only_macro_f1": 0.7854, "v11_naive_fusion_macro_f1": 0.7093, "v12_gated_fusion_macro_f1": 0.4592},
        "note": "v1.3 fine-tunes both encoders, uses adaptive softmax gating, and preserves a learned vision residual path. Distance bins use split metadata distance_m. Macro metrics in each bin average only classes present in that bin's ground truth to avoid sklearn warnings on absent classes.",
    }
    pred = test_ds.df.copy(); pred["true_id"] = te["y_true"]; pred["pred_id"] = te["y_pred"]; pred["pred_class"] = [CLASSES[i] for i in te["y_pred"]]
    pred["seismic_gate"] = te["gate_weights"][:,0]; pred["vision_gate"] = te["gate_weights"][:,1]; pred["distance_bin"] = [dist_bin(x) for x in te["distance_m"]]
    (MODEL_DIR / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (MODEL_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    pred.to_csv(MODEL_DIR / "test_predictions_with_gates.csv", index=False)

    print("\n=== REAL MULTIMODAL V1.3 TEST ===")
    print(f"Accuracy:          {overall['accuracy']:.4f}")
    print(f"Balanced accuracy: {overall['balanced_accuracy']:.4f}")
    print(f"Macro precision:   {overall['macro_precision']:.4f}")
    print(f"Macro recall:      {overall['macro_recall']:.4f}")
    print(f"Macro F1:          {overall['macro_f1']:.4f}")
    print(f"Mean seismic gate: {gate[0]:.4f}")
    print(f"Mean vision gate:  {gate[1]:.4f}")
    print("\nDistance-binned evaluation:")
    for name, b in bins.items():
        if b.get("n", 0) == 0: print(f"{name}: n=0")
        else: print(f"{name}: n={b['n']} acc={b['accuracy']:.3f} bal_acc={b['balanced_accuracy']:.3f} f1={b['macro_f1']:.3f} gate(seis={b['mean_seismic_gate']:.3f}, vision={b['mean_vision_gate']:.3f})")
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(cm)
    print("\n=== BASELINE COMPARISON ===")
    print("Seismic spectrogram Macro F1: 0.4097")
    print("Vision-only Macro F1:        0.7854")
    print("Naive fusion v1.1 Macro F1:  0.7093")
    print("Gated fusion v1.2 Macro F1:  0.4592")
    print(f"Fine-tuned fusion v1.3 F1:   {overall['macro_f1']:.4f}")
    print(f"\nBest checkpoint:\n{best_path}")


if __name__ == "__main__":
    main()
