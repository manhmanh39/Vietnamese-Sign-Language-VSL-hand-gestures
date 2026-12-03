#!/usr/bin/env python3
"""Audit split and label invariants before reporting held-out metrics."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/islr_manifest.csv")
    parser.add_argument("--label-map", type=Path, default=ROOT / "assets/labels/class_to_idx.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/evaluation_audit.json")
    args = parser.parse_args()
    manifest = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    label_map = args.label_map if args.label_map.is_absolute() else ROOT / args.label_map
    output = args.output if args.output.is_absolute() else ROOT / args.output
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"sample_id", "split", "class_id", "signer_id"}
    if not required.issubset(rows[0] if rows else {}):
        raise ValueError(f"Manifest must contain {sorted(required)}")
    split_counts = Counter(row["split"] for row in rows)
    split_signers = {split: {row["signer_id"] for row in rows if row["split"] == split and row["signer_id"]} for split in split_counts}
    overlaps = {f"{left}/{right}": sorted(split_signers[left] & split_signers[right]) for left in split_signers for right in split_signers if left < right}
    duplicate_ids = [key for key, value in Counter(row["sample_id"] for row in rows).items() if value > 1]
    labels = sorted({int(row["class_id"]) for row in rows})
    mapping = json.loads(label_map.read_text(encoding="utf-8"))
    mapping_values = sorted(int(value) for value in mapping.values())
    result = {
        "manifest": str(manifest),
        "samples": len(rows),
        "split_counts": dict(split_counts),
        "signers_per_split": {key: len(value) for key, value in split_signers.items()},
        "signer_overlap": overlaps,
        "duplicate_sample_ids": len(duplicate_ids),
        "manifest_class_range": [labels[0], labels[-1]] if labels else None,
        "label_map_classes": len(mapping),
        "checks": {
            "unique_sample_ids": not duplicate_ids,
            "signer_disjoint": not any(overlaps.values()),
            "contiguous_label_map": mapping_values == list(range(len(mapping_values))),
            "manifest_labels_covered": labels == list(range(len(mapping_values))),
        },
    }
    result["passed"] = all(result["checks"].values())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit("Evaluation setup audit failed")


if __name__ == "__main__":
    main()
