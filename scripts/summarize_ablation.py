#!/usr/bin/env python3
"""Build a comparable ablation table from evaluate.py metric JSON files."""
import argparse
import csv
import json
from pathlib import Path


def baseline_metrics(manifest_path, num_classes=420):
    with manifest_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    train_labels = [int(row["class_id"]) for row in rows if row["split"] == "train"]
    test_labels = [int(row["class_id"]) for row in rows if row["split"] == "test"]
    if not train_labels or not test_labels:
        raise ValueError(f"Manifest must contain train and test samples: {manifest_path}")
    counts = {}
    for label in train_labels:
        counts[label] = counts.get(label, 0) + 1
    majority_label = min(counts, key=lambda label: (-counts[label], label))
    majority_accuracy = sum(label == majority_label for label in test_labels) / len(test_labels)
    return {
        "majority_train_class": majority_label,
        "majority_top1": majority_accuracy,
        "random_top1": 1 / num_classes,
        "random_top5": min(5, num_classes) / num_classes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, action="append", default=None,
                        help="Directory containing metrics_*.json; repeat to compare devices.")
    parser.add_argument("--output", type=Path, default=Path("results/ablation.md"))
    parser.add_argument("--latency-output", type=Path, default=Path("results/latency.md"))
    args = parser.parse_args()
    rows = []
    for results_dir in args.results_dir or [Path("results")]:
        for path in sorted(results_dir.glob("metrics_*.json")):
            item = json.loads(path.read_text(encoding="utf-8"))
            if item.get("split") != "test":
                continue
            rows.append(item)
    if not rows:
        raise SystemExit("No test metrics found. Run scripts/evaluate.py first.")
    lines = ["# Held-out ablation", "", "All rows use the same held-out test split. Parameters and latency are measured by `scripts/evaluate.py`; latency includes preprocessing plus model inference on the recorded device.", "", "| Modality | Top-1 | Top-5 | Macro-F1 | Weighted-F1 | Params | Latency (ms/sample) | Device |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in sorted(rows, key=lambda value: (value["modality"], value.get("device", "not measured"))):
        params = row.get("parameters")
        params_text = f"{params:,}" if params is not None else "not recorded"
        latency = row.get("latency_ms_per_sample")
        latency_text = f"{latency:.2f}" if latency is not None else "not measured"
        device = row.get("device", "n/a")
        lines.append(f"| {row['modality']} | {row['top1']:.4f} | {row['top5']:.4f} | {row['macro_f1']:.4f} | {row['weighted_f1']:.4f} | {params_text} | {latency_text} | {device} |")
    baselines = baseline_metrics(Path("data/processed/islr_manifest.csv"))
    lines += [
        "",
        "## Baselines",
        "",
        "The random baseline is the expected chance rate for a uniform guess over 420 classes. "
        "The majority baseline predicts the most frequent training class and is scored on the same held-out test split.",
        "",
        "| Baseline | Top-1 | Top-5 |",
        "| --- | ---: | ---: |",
        f"| Uniform random (420 classes) | {baselines['random_top1']:.4f} | {baselines['random_top5']:.4f} |",
        f"| Training majority (class {baselines['majority_train_class']}) | {baselines['majority_top1']:.4f} | not applicable |",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    latency_lines = ["# Inference latency", "", "Measured by `scripts/evaluate.py` over the held-out test split. Values include preprocessing and model inference; they should only be compared within the same recorded device.", "", "| Modality | Device | Mean latency (ms/sample) | Approx. throughput (samples/s) |", "| --- | --- | ---: | ---: |"]
    for row in sorted(rows, key=lambda value: (value["modality"], value.get("device", "not measured"))):
        latency = row.get("latency_ms_per_sample")
        device = row.get("device", "n/a")
        if latency is None or latency <= 0:
            latency_lines.append(f"| {row['modality']} | {device} | not measured | not measured |")
        else:
            latency_lines.append(f"| {row['modality']} | {device} | {latency:.2f} | {1000 / latency:.1f} |")
    args.latency_output.parent.mkdir(parents=True, exist_ok=True)
    args.latency_output.write_text("\n".join(latency_lines) + "\n", encoding="utf-8")
    print(args.output)
    print(args.latency_output)


if __name__ == "__main__":
    main()
