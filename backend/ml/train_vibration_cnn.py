
"""
VibraFauna v0.3 - First Vibration CNN

Input:
    synthetic NPZ vibration recordings

Preprocessing:
    2-second windows, 1-second hop
    scipy spectrogram
    log power
    per-window standardization

Model:
    small 2D CNN

Important:
    This model is a SOFTWARE PIPELINE PROOF using synthetic signals.
    It is not a real-world animal classifier.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.signal import spectrogram
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = PROJECT_ROOT / "data" / "ml"
OUTPUT_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["cow", "wild_boar", "human", "deer"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

WINDOW_SECONDS = 2.0
HOP_SECONDS = 1.0
MAX_FREQ_HZ = 60.0

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def load_recordings(split_name: str):
    path = ML_DIR / f"{split_name}_recordings.json"
    return json.loads(path.read_text(encoding="utf-8"))


def recording_to_windows(path: str, label: str):
    data = np.load(path, allow_pickle=True)
    signal = data["signal"].astype(np.float32)
    time = data["time"].astype(np.float32)

    if len(time) < 2:
        raise ValueError(f"Invalid time axis: {path}")

    fs = float(1.0 / (time[1] - time[0]))
    win = max(32, int(WINDOW_SECONDS * fs))
    hop = max(1, int(HOP_SECONDS * fs))

    examples = []

    for start in range(0, len(signal) - win + 1, hop):
        segment = signal[start:start + win]

        f, t, spec = spectrogram(
            segment,
            fs=fs,
            nperseg=min(256, len(segment)),
            noverlap=min(128, len(segment) // 2),
            scaling="density",
            mode="magnitude",
        )

        mask = f <= MAX_FREQ_HZ
        spec = spec[mask]

        # Stabilize dynamic range.
        spec = np.log1p(spec)

        mean = spec.mean()
        std = spec.std() + 1e-6
        spec = (spec - mean) / std

        examples.append(spec.astype(np.float32))

    return examples, CLASS_TO_ID[label]


class SpectrogramDataset(Dataset):
    def __init__(self, recordings):
        self.samples = []
        for item in recordings:
            windows, y = recording_to_windows(item["path"], item["label"])
            for x in windows:
                self.samples.append((x, y))

        if not self.samples:
            raise RuntimeError("No spectrogram samples were generated.")

        # Infer common shape and enforce it.
        shapes = {x.shape for x, _ in self.samples}
        if len(shapes) != 1:
            raise RuntimeError(f"Spectrogram shapes differ: {shapes}")

        self.shape = next(iter(shapes))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        x = torch.from_numpy(x).unsqueeze(0)
        y = torch.tensor(y, dtype=torch.long)
        return x, y


class VibrationCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate(model, loader, criterion):
    model.eval()
    total = correct = 0
    loss_sum = 0.0
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)

            loss_sum += loss.item() * y.size(0)
            preds = logits.argmax(dim=1)

            total += y.size(0)
            correct += (preds == y).sum().item()

            for true, pred in zip(y.cpu().numpy(), preds.cpu().numpy()):
                confusion[true, pred] += 1

    return loss_sum / total, correct / total, confusion


def main():
    print(f"Device: {DEVICE}")

    train_records = load_recordings("train")
    val_records = load_recordings("val")
    test_records = load_recordings("test")

    train_ds = SpectrogramDataset(train_records)
    val_ds = SpectrogramDataset(val_records)
    test_ds = SpectrogramDataset(test_records)

    print(f"Train recordings: {len(train_records)}")
    print(f"Val recordings:   {len(val_records)}")
    print(f"Test recordings:  {len(test_records)}")
    print(f"Train windows:    {len(train_ds)}")
    print(f"Val windows:      {len(val_ds)}")
    print(f"Test windows:     {len(test_ds)}")
    print(f"Spectrogram size: {train_ds.shape}")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = VibrationCNN(len(CLASSES)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 20
    best_val_acc = -1.0
    best_path = OUTPUT_DIR / "vibration_cnn_synthetic_best.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total = correct = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            total += y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss = running_loss / total
        train_acc = correct / total

        val_loss, val_acc, _ = evaluate(model, val_loader, criterion)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": CLASSES,
                    "spectrogram_shape": train_ds.shape,
                    "window_seconds": WINDOW_SECONDS,
                    "hop_seconds": HOP_SECONDS,
                    "max_freq_hz": MAX_FREQ_HZ,
                    "synthetic": True,
                },
                best_path,
            )

    checkpoint = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc, confusion = evaluate(model, test_loader, criterion)

    print("\n=== FINAL SYNTHETIC TEST ===")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.3f}")
    print("\nConfusion matrix (rows=true, columns=pred):")
    print(confusion)

    print("\nClasses:")
    for i, name in enumerate(CLASSES):
        print(f"  {i}: {name}")

    print(f"\nBest model saved to:\n{best_path}")
    print("\nIMPORTANT: These metrics are only a synthetic proof-of-concept.")


if __name__ == "__main__":
    main()
