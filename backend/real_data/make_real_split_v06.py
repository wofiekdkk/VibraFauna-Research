from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_sharded"
OUT_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_splits_v06"

CLASSES = [
    "HOMINIDAE", "ELEPHANTIDAE", "SUIDAE", "BOVIDAE",
    "GIRAFFIDAE", "EQUIDAE", "NUMIDIDAE"
]
CAP_PER_CLASS = 164
BLOCK_SIZE = 200
SEED = 42

def main():
    metadata_path = DATA_DIR / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(metadata_path)

    required = {"class_name","seis_id","source_trace_index","distance_m",
                "shard","index_in_shard"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing metadata columns: {sorted(missing)}")

    df = df[df["class_name"].isin(CLASSES)].copy()

    parts = []
    for ci, name in enumerate(CLASSES):
        part = df[df["class_name"] == name].copy()
        if len(part) < CAP_PER_CLASS:
            raise RuntimeError(f"{name}: {len(part)} available, need {CAP_PER_CLASS}")
        rng = np.random.default_rng(SEED + ci)
        idx = rng.choice(part.index.to_numpy(), CAP_PER_CLASS, replace=False)
        parts.append(part.loc[idx])

    selected = pd.concat(parts, ignore_index=True)
    selected.insert(0, "dataset_index", np.arange(len(selected), dtype=np.int64))
    selected["group_id"] = (
        selected["seis_id"].astype(str) + "_" +
        (selected["source_trace_index"] // BLOCK_SIZE).astype(str)
    )

    X = np.zeros((len(selected), 1), dtype=np.float32)
    y = selected["class_name"].to_numpy()
    groups = selected["group_id"].to_numpy()

    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=SEED
    )
    fold_of = np.full(len(selected), -1, dtype=np.int64)

    for fold_idx, (_, holdout_idx) in enumerate(splitter.split(X, y, groups)):
        fold_of[holdout_idx] = fold_idx

    train = selected[fold_of >= 2].copy()
    val = selected[fold_of == 1].copy()
    test = selected[fold_of == 0].copy()

    tg, vg, teg = set(train.group_id), set(val.group_id), set(test.group_id)
    assert tg.isdisjoint(vg) and tg.isdisjoint(teg) and vg.isdisjoint(teg)

    selected.to_csv(OUT_DIR / "selected_metadata.csv", index=False)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    val.to_csv(OUT_DIR / "val.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)

    manifest = {
        "classes": CLASSES,
        "cap_per_class": CAP_PER_CLASS,
        "total_selected": len(selected),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "group_definition": "seis_id + floor(source_trace_index / block_size)",
        "block_size": BLOCK_SIZE,
        "split": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "test_fold": 0,
        "validation_fold": 1,
        "train_folds": [2,3,4],
        "warning": "Event-block grouping is a proxy because optimized metadata has no timestamps/session IDs."
    }
    (OUT_DIR / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("=== VibraFauna v0.6 split ===")
    print(f"Selected: {len(selected)}")
    print(f"Groups:   {selected.group_id.nunique()}")
    print(f"Train:    {len(train)}")
    print(f"Val:      {len(val)}")
    print(f"Test:     {len(test)}")

    for name, part in [("Train", train), ("Val", val), ("Test", test)]:
        print(f"\n{name} class counts:")
        print(part["class_name"].value_counts().sort_index().to_string())
        print(
            f"{name} distance: mean={part.distance_m.mean():.2f} m, "
            f"min={part.distance_m.min():.2f}, max={part.distance_m.max():.2f}"
        )

    print("\nGroup overlap: train/val/test = NONE")

if __name__ == "__main__":
    main()
