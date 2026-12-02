from __future__ import annotations

import csv
import json
from pathlib import Path
import netCDF4 as nc
import numpy as np

PROJECT_ROOT = Path(r"D:\VibraFauna")
SOURCE = PROJECT_ROOT / "data" / "real" / "SeisSavanna" / "dset_allspec_150_chunks_clean.nc"
OUTPUT = PROJECT_ROOT / "data" / "real" / "SeisSavanna_sharded"
SHARD_SIZE = 1000

CLASS_NAMES = {
    0: "HOMINIDAE",
    1: "ELEPHANTIDAE",
    2: "SUIDAE",
    3: "FELIDAE",
    4: "NUMIDIDAE",
    5: "BOVIDAE",
    6: "GIRAFFIDAE",
    7: "HYAENIDAE",
    8: "LEPORIDAE",
    9: "EQUIDAE",
    10: "MUSTELIDAE",
    11: "HIPPOPOTAMIDAE",
}


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source not found: {SOURCE}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata_path = OUTPUT / "metadata.csv"
    manifest_path = OUTPUT / "manifest.json"

    print("Opening source NetCDF...")
    with nc.Dataset(SOURCE, "r") as ds:
        n = len(ds.dimensions["traces"])
        chunk_var = ds.variables["chunk"]
        image_var = ds.variables["image"]
        class_var = ds.variables["class"]
        distance_var = ds.variables["distance"]
        seis_var = ds.variables["seis"]

        print(f"Source recordings: {n:,}")
        print(f"Shard size: {SHARD_SIZE:,}")
        print("Output uses float32 seismic + uint8 images.")
        print("This will create roughly 5 GB of optimized data.")

        with metadata_path.open("w", newline="", encoding="utf-8") as mf:
            writer = csv.writer(mf)
            writer.writerow([
                "shard", "index_in_shard", "source_trace_index",
                "class_id", "class_name", "distance_m", "seis_id"
            ])

            shard_count = (n + SHARD_SIZE - 1) // SHARD_SIZE
            shard_info = []

            for start in range(0, n, SHARD_SIZE):
                end = min(start + SHARD_SIZE, n)
                count = end - start
                shard_id = start // SHARD_SIZE

                print(f"Shard {shard_id+1}/{shard_count}: traces {start:,}..{end-1:,}")

                # netCDF4 loads just this block rather than the complete file.
                seismic = np.asarray(chunk_var[start:end], dtype=np.float32)
                images_raw = np.asarray(image_var[start:end])
                images = np.clip(images_raw, 0, 255).astype(np.uint8)

                classes = np.asarray(class_var[start:end], dtype=np.int64)
                distances = np.asarray(distance_var[start:end], dtype=np.float32)
                seis_ids = np.asarray(seis_var[start:end], dtype=np.int64)

                sfile = OUTPUT / f"seismic_{shard_id:03d}.npy"
                ifile = OUTPUT / f"images_{shard_id:03d}.npy"
                np.save(sfile, seismic)
                np.save(ifile, images)

                writer.writerows([
                    [
                        shard_id,
                        j,
                        start + j,
                        int(classes[j]),
                        CLASS_NAMES.get(int(classes[j]), str(int(classes[j]))),
                        float(distances[j]),
                        int(seis_ids[j]),
                    ]
                    for j in range(count)
                ])

                shard_info.append({
                    "shard": shard_id,
                    "start_source_trace": start,
                    "end_source_trace_exclusive": end,
                    "count": count,
                    "seismic_file": sfile.name,
                    "images_file": ifile.name,
                    "seismic_shape": list(seismic.shape),
                    "images_shape": list(images.shape),
                })

                del seismic, images_raw, images, classes, distances, seis_ids

    manifest = {
        "source": str(SOURCE),
        "source_modified": False,
        "source_recordings": n,
        "shard_size": SHARD_SIZE,
        "shards": shard_info,
        "storage_format": "NumPy .npy shards + metadata.csv",
        "seismic_dtype": "float32",
        "image_dtype": "uint8",
        "note": "This optimized copy contains all cleaned traces and corresponding camera images; original NetCDF remains untouched.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    total_seismic = sum((OUTPUT / x["seismic_file"]).stat().st_size for x in shard_info)
    total_images = sum((OUTPUT / x["images_file"]).stat().st_size for x in shard_info)
    total = sum(x["count"] for x in shard_info)
    print("\nDONE")
    print(f"Recordings extracted: {total:,}")
    print(f"Seismic storage: {total_seismic/1024**3:.2f} GB")
    print(f"Image storage:   {total_images/1024**3:.2f} GB")
    print(f"Total storage:   {(total_seismic+total_images)/1024**3:.2f} GB")
    print(f"Output: {OUTPUT}")
    print("Original NetCDF was NOT modified.")


if __name__ == "__main__":
    main()
