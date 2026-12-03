# scripts/data/merge_vsl_datasets.py – merge dataset manifests and create train/val/test splits

"""Utility to combine all VSL dataset manifests into a single, leak‑free split.

Each dataset directory under ``datasets/`` is expected to contain a ``manifest.csv``
with two columns: ``video_path`` and ``gloss``.  This script reads all manifests,
removes duplicate gloss entries, and performs a round‑robin split so that the
same gloss never appears in more than one split.

Outputs are written to ``VSL_Dataset/combined/`` as ``train_manifest.csv``,
``val_manifest.csv`` and ``test_manifest.csv``.
"""

import csv
import random
from pathlib import Path
from collections import defaultdict

def load_manifests(base_dir: Path):
    records = []
    for manifest in base_dir.rglob("manifest.csv"):
        with open(manifest, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                video = row.get("video_path") or row.get("path")
                gloss = row.get("gloss")
                if video and gloss:
                    records.append({"video_path": video, "gloss": gloss})
    return records

def split_records(records, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    random.seed(seed)
    # Group by gloss to avoid leakage
    gloss_groups = defaultdict(list)
    for r in records:
        gloss_groups[r["gloss"]].append(r)
    # Shuffle gloss groups
    gloss_items = list(gloss_groups.items())
    random.shuffle(gloss_items)
    train, val, test = [], [], []
    for gloss, group in gloss_items:
        r = random.random()
        if r < train_ratio:
            train.extend(group)
        elif r < train_ratio + val_ratio:
            val.extend(group)
        else:
            test.extend(group)
    return train, val, test

def write_manifest(records, out_path: Path):
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_path", "gloss"])
        for r in records:
            writer.writerow([r["video_path"], r["gloss"]])

def main():
    base = Path("datasets")
    combined_dir = Path("VSL_Dataset/combined")
    combined_dir.mkdir(parents=True, exist_ok=True)
    all_records = load_manifests(base)
    print(f"Loaded {len(all_records)} records from all manifests.")
    train, val, test = split_records(all_records)
    write_manifest(train, combined_dir / "train_manifest.csv")
    write_manifest(val, combined_dir / "val_manifest.csv")
    write_manifest(test, combined_dir / "test_manifest.csv")
    print("Splits written:")
    print(f"  train: {len(train)}")
    print(f"  val:   {len(val)}")
    print(f"  test:  {len(test)}")

if __name__ == "__main__":
    main()
