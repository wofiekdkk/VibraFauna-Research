"""
VibraFauna - SeisSavanna subset extractor.

Default selection:
  classes 0,1,2,5
  <=100 m
  164 recordings/class
  total = 656

The large source NetCDF is read selectively and never modified.
"""
from __future__ import annotations
import argparse
import csv
import json
import pickle
from pathlib import Path
import netCDF4 as nc
import numpy as np

CLASS_NAMES = {
    0: "HOMINIDAE",
    1: "ELEPHANTIDAE",
    2: "SUIDAE",
    5: "BOVIDAE",
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "real" / "SeisSavanna" / "dset_allspec_150_chunks_clean.nc"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "real" / "SeisSavanna_subset"

def args():
    p = argparse.ArgumentParser()
    p.add_argument("--max-distance", type=float, default=100.0)
    p.add_argument("--samples-per-class", type=int, default=164)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--source", default=str(DEFAULT_SOURCE))
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return p.parse_args()

def choose(classes, distances, n, max_distance, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    counts = {}
    for cid in CLASS_NAMES:
        eligible = np.flatnonzero((classes == cid) & (distances <= max_distance))
        if len(eligible) < n:
            raise RuntimeError(
                f"{CLASS_NAMES[cid]} has {len(eligible)} eligible traces; "
                f"cannot select {n} at <= {max_distance} m."
            )
        selected = rng.choice(eligible, size=n, replace=False)
        chosen.extend(selected.tolist())
        counts[cid] = {"available": int(len(eligible)), "selected": int(n)}
    chosen = np.asarray(chosen, dtype=np.int64)
    rng.shuffle(chosen)
    return chosen, counts

def main():
    a = args()
    source = Path(a.source).resolve()
    out = Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not source.exists():
        raise FileNotFoundError(f"Source not found: {source}")

    with nc.Dataset(source, "r") as ds:
        required = {"chunk", "image", "class", "distance", "seis"}
        missing = required - set(ds.variables)
        if missing:
            raise RuntimeError(f"Missing variables: {sorted(missing)}")

        classes = np.asarray(ds.variables["class"][:], dtype=np.int64)
        distances = np.asarray(ds.variables["distance"][:], dtype=np.float32)

        selected, counts = choose(classes, distances, a.samples_per_class, a.max_distance, a.seed)
        total = len(selected)

        seismic = np.empty((total, 3, 2048), dtype=np.float32)
        images = np.empty((total, 128, 128, 3), dtype=np.uint8)
        rows = []

        print(f"Source traces: {len(classes):,}")
        print(f"Selected: {total:,} ({a.samples_per_class}/class, <= {a.max_distance} m)")

        for j, i in enumerate(selected):
            seismic[j] = np.asarray(ds.variables["chunk"][i], dtype=np.float32)
            img = np.asarray(ds.variables["image"][i])
            images[j] = np.clip(img, 0, 255).astype(np.uint8)

            cid = int(ds.variables["class"][i])
            rows.append({
                "subset_index": j,
                "source_trace_index": int(i),
                "class_id": cid,
                "class_name": CLASS_NAMES[cid],
                "distance_m": float(ds.variables["distance"][i]),
                "seis_id": int(ds.variables["seis"][i]),
            })

            if (j + 1) % 50 == 0 or j + 1 == total:
                print(f"  extracted {j+1}/{total}")

    np.save(out / "seismic.npy", seismic)
    np.save(out / "images.npy", images)

    with open(out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

    class_dict = CLASS_NAMES.copy()
    pkl = source.parent / "class_dict.pkl"
    if pkl.exists():
        try:
            with open(pkl, "rb") as f:
                loaded = pickle.load(f)
            class_dict = {int(k): str(v) for k, v in loaded.items()}
        except Exception:
            pass

    (out / "class_dict.json").write_text(json.dumps(class_dict, indent=2), encoding="utf-8")
    manifest = {
        "source": str(source),
        "selected_traces": total,
        "max_distance_m": a.max_distance,
        "samples_per_class": a.samples_per_class,
        "classes": CLASS_NAMES,
        "selection_counts": counts,
        "seismic_shape": list(seismic.shape),
        "image_shape": list(images.shape),
        "source_modified": False,
    }
    (out / "extraction_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nDONE")
    print(f"Output: {out}")
    print(f"Seismic: {seismic.nbytes / 1024**2:.1f} MB")
    print(f"Images:  {images.nbytes / 1024**2:.1f} MB")
    print("Original NetCDF was not modified.")

if __name__ == "__main__":
    main()
