#!/usr/bin/env python3
"""Paired bootstrap and exact McNemar comparison for two prediction files."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def load_predictions(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"sample_id", "y_true", "y_pred"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain columns {sorted(required)}.")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate sample_id values in {path}.")
    return {row["sample_id"]: (int(row["y_true"]), int(row["y_pred"])) for row in rows}


def paired_comparison(fusion, baseline, seed=42, replicates=5000):
    if replicates < 1:
        raise ValueError("replicates must be positive.")
    if fusion.keys() != baseline.keys():
        raise ValueError("Prediction files must contain the same sample IDs.")
    sample_ids = list(baseline)
    if any(fusion[sample_id][0] != baseline[sample_id][0] for sample_id in sample_ids):
        raise ValueError("Prediction files disagree on ground-truth labels.")

    baseline_correct = np.asarray([
        baseline[sample_id][0] == baseline[sample_id][1] for sample_id in sample_ids
    ])
    fusion_correct = np.asarray([
        fusion[sample_id][0] == fusion[sample_id][1] for sample_id in sample_ids
    ])
    delta = float(fusion_correct.mean() - baseline_correct.mean())

    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = rng.integers(0, len(sample_ids), size=len(sample_ids))
        deltas[index] = np.mean(
            fusion_correct[sample].astype(np.int8)
            - baseline_correct[sample].astype(np.int8)
        )
    lower, upper = np.quantile(deltas, [0.025, 0.975])

    fusion_only_correct = int(np.sum(fusion_correct & ~baseline_correct))
    baseline_only_correct = int(np.sum(baseline_correct & ~fusion_correct))
    discordant = fusion_only_correct + baseline_only_correct
    smaller_count = min(fusion_only_correct, baseline_only_correct)
    mcnemar_p = min(
        1.0,
        2.0 * sum(math.comb(discordant, count) for count in range(smaller_count + 1))
        / (2 ** discordant),
    ) if discordant else 1.0
    return {
        "samples": len(sample_ids),
        "fusion_top1": float(fusion_correct.mean()),
        "baseline_top1": float(baseline_correct.mean()),
        "delta_top1": delta,
        "paired_bootstrap_ci95": {"lower": float(lower), "upper": float(upper)},
        "bootstrap_replicates": replicates,
        "bootstrap_probability_delta_nonpositive": float(np.mean(deltas <= 0)),
        "mcnemar_discordant": {
            "fusion_only_correct": fusion_only_correct,
            "baseline_only_correct": baseline_only_correct,
        },
        "mcnemar_exact_two_sided_p": mcnemar_p,
        "seed": seed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion", type=Path, default=Path("results/test/predictions_late_fusion.csv"))
    parser.add_argument("--baseline", type=Path, default=Path("results/test/predictions_pose_tcn.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/test/paired_fusion_vs_pose.json"))
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = paired_comparison(
        load_predictions(args.fusion),
        load_predictions(args.baseline),
        seed=args.seed,
        replicates=args.replicates,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
