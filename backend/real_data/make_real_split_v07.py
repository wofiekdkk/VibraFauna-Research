
"""
VibraFauna v0.7 — corrected-label, balanced group-aware split search.

IMPORTANT:
For the cleaned NetCDF/sharded data, class_dict.pkl is the authoritative
mapping actually used during extraction:
0 HOMINIDAE, 1 ELEPHANTIDAE, 2 SUIDAE, 3 FELIDAE, 4 NUMIDIDAE,
5 BOVIDAE, 6 GIRAFFIDAE, 7 HYAENIDAE, 8 LEPORIDAE, 9 EQUIDAE,
10 MUSTELIDAE, 11 HIPPOPOTAMIDAE.

The info.txt contains a different indexing convention; it should not be used
to relabel the cleaned NetCDF. This script therefore uses the already-correct
class_name values in SeisSavanna_sharded/metadata.csv.

This version:
- selects 164 examples per class for 7 classes
- uses group = seis_id + floor(source_trace_index / 200)
- tries many StratifiedGroupKFold seeds
- chooses the split closest to target 70/15/15 counts while retaining
  zero group overlap
- reports the final class counts and distance distributions

It does NOT claim event-level leakage prevention because timestamps/session
IDs were not preserved in the optimized metadata.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_sharded"
OUT_DIR = PROJECT_ROOT / "data" / "real" / "SeisSavanna_splits_v07"

CLASSES = [
    "HOMINIDAE",
    "ELEPHANTIDAE",
    "SUIDAE",
    "BOVIDAE",
    "GIRAFFIDAE",
    "EQUIDAE",
    "NUMIDIDAE",
]
CAP = 164
BLOCK = 200
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}


def select_balanced(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for ci, cls in enumerate(CLASSES):
        part = df[df["class_name"] == cls].copy()
        if len(part) < CAP:
            raise RuntimeError(f"{cls} has {len(part)} examples; need {CAP}.")
        rng = np.random.default_rng(42 + ci)
        take = rng.choice(part.index.to_numpy(), CAP, replace=False)
        parts.append(part.loc[take])
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "dataset_index", np.arange(len(out)))
    out["group_id"] = (
        out["seis_id"].astype(str) + "_" +
        (out["source_trace_index"] // BLOCK).astype(str)
    )
    return out


def score_split(df, fold_of):
    # Penalize deviation from 70/15/15 per class strongly.
    score = 0.0
    details = {}
    for cls in CLASSES:
        total = int((df["class_name"] == cls).sum())
        counts = {}
        for name, fold in [("test", 0), ("val", 1), ("train", None)]:
            if name == "test":
                n = int(((df["class_name"] == cls) & (fold_of == 0)).sum())
            elif name == "val":
                n = int(((df["class_name"] == cls) & (fold_of == 1)).sum())
            else:
                n = int(((df["class_name"] == cls) & (fold_of >= 2)).sum())
            counts[name] = n
            target = TARGET[name] * total
            score += ((n - target) / max(target, 1)) ** 2
        details[cls] = counts
    # Also reward useful absolute test/val minima.
    for cls in CLASSES:
        if details[cls]["test"] < 15:
            score += 10.0
        if details[cls]["val"] < 15:
            score += 5.0
    return score, details


def main():
    metadata = DATA_DIR / "metadata.csv"
    if not metadata.exists():
        raise FileNotFoundError(metadata)

    df = pd.read_csv(metadata)
    selected = select_balanced(df)

    X = np.zeros((len(selected), 1), dtype=np.float32)
    y = selected["class_name"].to_numpy()
    groups = selected["group_id"].to_numpy()

    best = None

    for seed in range(0, 500):
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=seed
        )
        fold_of = np.full(len(selected), -1, dtype=np.int64)

        for fold_idx, (_, holdout) in enumerate(splitter.split(X, y, groups)):
            fold_of[holdout] = fold_idx

        if np.any(fold_of < 0):
            continue

        score, details = score_split(selected, fold_of)

        if best is None or score < best["score"]:
            best = {"score": score, "seed": seed, "fold_of": fold_of.copy(), "details": details}

    if best is None:
        raise RuntimeError("No valid split found.")

    fold_of = best["fold_of"]
    selected["split"] = np.where(
        fold_of == 0, "test",
        np.where(fold_of == 1, "val", "train")
    )

    train = selected[selected["split"] == "train"].copy()
    val = selected[selected["split"] == "val"].copy()
    test = selected[selected["split"] == "test"].copy()

    tg, vg, teg = set(train.group_id), set(val.group_id), set(test.group_id)
    assert tg.isdisjoint(vg)
    assert tg.isdisjoint(teg)
    assert vg.isdisjoint(teg)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected.to_csv(OUT_DIR / "selected_metadata.csv", index=False)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    val.to_csv(OUT_DIR / "val.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)

    manifest = {
        "class_mapping_source": "SeisSavanna_sharded/metadata.csv (derived from cleaned NetCDF class_dict.pkl)",
        "classes": CLASSES,
        "cap_per_class": CAP,
        "total_selected": int(len(selected)),
        "train": int(len(train)),
        "val": int(len(val)),
        "test": int(len(test)),
        "group_definition": "seis_id + floor(source_trace_index / 200)",
        "block_size": BLOCK,
        "candidate_seeds": 500,
        "chosen_seed": int(best["seed"]),
        "objective_score": float(best["score"]),
        "target_ratios": TARGET,
        "event_metadata_warning": "This is group/block leakage control, not true event/session grouping.",
    }
    (OUT_DIR / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("=== VibraFauna v0.7 split ===")
    print(f"Selected: {len(selected)}")
    print(f"Chosen seed: {best['seed']}")
    print(f"Score: {best['score']:.4f}")
    print(f"Groups: {selected.group_id.nunique()}")
    print(f"Train: {len(train)}")
    print(f"Val: {len(val)}")
    print(f"Test: {len(test)}")

    for name, part in [("TRAIN", train), ("VAL", val), ("TEST", test)]:
        print(f"\n{name} class counts:")
        print(part["class_name"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_string())
        print(
            f"{name} distance: mean={part.distance_m.mean():.2f} m, "
            f"min={part.distance_m.min():.2f}, max={part.distance_m.max():.2f}"
        )

    print("\nGroup overlap: NONE")
    print("\nNOTE: Use class_name from metadata.csv; do NOT remap with info.txt.")


if __name__ == "__main__":
    main()
