
"""
VibraFauna v0.3 - Spectrogram Dataset Builder
Creates train/validation/test index files WITHOUT segment-level leakage.

We split by RECORDING:
- 3 recordings/class -> train
- 1 recording/class -> validation
- 1 recording/class -> test

Each recording is later converted into overlapping spectrogram windows.
"""
from pathlib import Path
import json
import random

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "simulated"
ML_DIR = PROJECT_ROOT / "data" / "ml"
ML_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["cow", "wild_boar", "human", "deer"]


def main():
    random.seed(42)

    split = {"train": [], "val": [], "test": []}

    for label in CLASSES:
        files = sorted(DATA_DIR.glob(f"{label}_[0-9][0-9].npz"))
        if len(files) < 5:
            raise FileNotFoundError(
                f"Expected at least 5 recordings for {label}, found {len(files)}"
            )

        files = files[:5]
        random.shuffle(files)

        assignments = {
            "train": files[:3],
            "val": files[3:4],
            "test": files[4:5],
        }

        for name, paths in assignments.items():
            for p in paths:
                split[name].append({
                    "path": str(p),
                    "label": label,
                })

    for name in split:
        random.shuffle(split[name])
        out = ML_DIR / f"{name}_recordings.json"
        out.write_text(json.dumps(split[name], indent=2), encoding="utf-8")
        print(f"{name}: {len(split[name])} recordings -> {out}")

    summary = {
        "classes": CLASSES,
        "recordings_per_class": 5,
        "train_recordings_per_class": 3,
        "val_recordings_per_class": 1,
        "test_recordings_per_class": 1,
        "window_seconds": 2.0,
        "hop_seconds": 1.0,
        "note": "Split is by recording to avoid temporal-window leakage.",
    }
    (ML_DIR / "dataset_config.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nDataset split created successfully.")


if __name__ == "__main__":
    main()
