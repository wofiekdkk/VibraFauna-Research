
"""
VibraFauna v0.5 — leakage-safe real-data split.

Input:
    data/real/SeisSavanna_sharded/metadata.csv

Selection:
    7 classes with 164 examples/class:
      0 HOMINIDAE
      1 ELEPHANTIDAE
      2 SUIDAE
      5 BOVIDAE
      6 GIRAFFIDAE
      9 EQUIDAE
      4 NUMIDIDAE

Why 164?
    SUIDAE has only 164 recordings in the full cleaned dataset, so it
    determines the balanced class cap.

Split:
    StratifiedGroupKFold, 5 folds.
    Fold 0 = test
    Fold 1 = validation
    Folds 2-4 = train

Grouping:
    seis_id, so the same seismic station/group is not intentionally placed
    in multiple splits.

Output:
    data/real/SeisSavanna_splits/
      selected_metadata.csv
      train.csv
      val.csv
      test.csv
      split_manifest.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_sharded"
OUT_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_splits"

CLASS_ORDER = [
    "HOMINIDAE",
    "ELEPHANTIDAE",
    "SUIDAE",
    "BOVIDAE",
    "GIRAFFIDAE",
    "EQUIDAE",
    "NUMIDIDAE",
]

CAP_PER_CLASS = 164
SEED = 42


def main() -> None:
    metadata_path = DATA_DIR / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(metadata_path)

    missing = {"class_name", "seis_id", "distance_m", "shard", "index_in_shard"} - set(df.columns)
    if missing:
        raise RuntimeError(f"Metadata is missing columns: {sorted(missing)}")

    # Keep only the planned 7 classes.
    df = df[df["class_name"].isin(CLASS_ORDER)].copy()

    # Balanced class cap, deterministic.
    parts = []
    for class_name in CLASS_ORDER:
        class_df = df[df["class_name"] == class_name].copy()

        if len(class_df) < CAP_PER_CLASS:
            raise RuntimeError(
                f"{class_name}: only {len(class_df)} examples, "
                f"need {CAP_PER_CLASS}"
            )

        # Stable sample using NumPy RNG.
        rng = np.random.default_rng(SEED + CLASS_ORDER.index(class_name))
        chosen_idx = rng.choice(class_df.index.to_numpy(), size=CAP_PER_CLASS, replace=False)
        parts.append(class_df.loc[chosen_idx])

    selected = pd.concat(parts, ignore_index=True)

    # Make a compact integer row ID.
    selected.insert(0, "dataset_index", np.arange(len(selected), dtype=np.int64))

    # Group-aware 5-fold split.
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    X = np.zeros((len(selected), 1), dtype=np.float32)
    y = selected["class_name"].to_numpy()
    groups = selected["seis_id"].to_numpy()

    folds = []
    for fold_idx, (train_idx, holdout_idx) in enumerate(
        splitter.split(X, y, groups=groups)
    ):
        folds.append((fold_idx, train_idx, holdout_idx))

    # Fold 0 = test, fold 1 = validation, all remaining = train.
    test_idx = folds[0][2]
    val_idx = folds[1][2]
    train_idx = np.concatenate([folds[0][1], folds[1][1]])

    # The concatenation above can include fold 0/1 holdouts in the opposite
    # partition. Instead define partitions directly from fold membership.
    fold_of = np.full(len(selected), -1, dtype=np.int64)
    for fold_idx, _, holdout_idx in folds:
        fold_of[holdout_idx] = fold_idx

    test_mask = fold_of == 0
    val_mask = fold_of == 1
    train_mask = np.isin(fold_of, [2, 3, 4])

    train = selected.loc[train_mask].copy()
    val = selected.loc[val_mask].copy()
    test = selected.loc[test_mask].copy()

    # Sanity: no group overlap.
    train_groups = set(train["seis_id"])
    val_groups = set(val["seis_id"])
    test_groups = set(test["seis_id"])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    selected.to_csv(OUT_DIR / "selected_metadata.csv", index=False)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    val.to_csv(OUT_DIR / "val.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)

    manifest = {
        "classes": CLASS_ORDER,
        "cap_per_class": CAP_PER_CLASS,
        "total_selected": int(len(selected)),
        "train": int(len(train)),
        "val": int(len(val)),
        "test": int(len(test)),
        "group_column": "seis_id",
        "split_method": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "test_fold": 0,
        "validation_fold": 1,
        "train_folds": [2, 3, 4],
        "seed": SEED,
    }

    (OUT_DIR / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("=== VibraFauna real-data split ===")
    print(f"Selected: {len(selected)}")
    print(f"Train:    {len(train)}")
    print(f"Val:      {len(val)}")
    print(f"Test:     {len(test)}")
    print(f"Train groups: {train_groups}")
    print(f"Val groups:   {val_groups}")
    print(f"Test groups:  {test_groups}")
    print("\nTrain class counts:")
    print(train["class_name"].value_counts().sort_index().to_string())
    print("\nVal class counts:")
    print(val["class_name"].value_counts().sort_index().to_string())
    print("\nTest class counts:")
    print(test["class_name"].value_counts().sort_index().to_string())
    print("\nNo seismic-group overlap between train/val/test: YES")


if __name__ == "__main__":
    main()
