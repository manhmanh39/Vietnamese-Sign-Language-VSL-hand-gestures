#!/usr/bin/env python3
"""Tune a probability-level RGB/skeleton/pose fusion using validation predictions."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODALITIES = ("rgb", "skeleton", "pose_tcn")
GRID_DENOMINATOR = 10


def load_probabilities(results_dir, modality):
    path = results_dir / f"probabilities_{modality}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing probability output: {path}")
    with np.load(path, allow_pickle=False) as data:
        sample_ids = data["sample_ids"].astype(str)
        labels = data["labels"].astype(np.int64)
        probabilities = data["probabilities"].astype(np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] != len(labels):
        raise ValueError(f"Invalid probability shape in {path}.")
    if len(sample_ids) != len(labels) or not np.isfinite(probabilities).all():
        raise ValueError(f"Invalid IDs, labels, or non-finite probabilities in {path}.")
    return sample_ids, labels, probabilities


def load_aligned_predictions(results_dir):
    outputs = [load_probabilities(results_dir, modality) for modality in MODALITIES]
    reference_ids, reference_labels, reference_probabilities = outputs[0]
    for modality, (sample_ids, labels, probabilities) in zip(MODALITIES[1:], outputs[1:]):
        if not np.array_equal(sample_ids, reference_ids):
            raise ValueError(f"{modality} sample IDs do not match RGB evaluation order.")
        if not np.array_equal(labels, reference_labels):
            raise ValueError(f"{modality} labels do not match RGB labels.")
        if probabilities.shape != reference_probabilities.shape:
            raise ValueError(f"{modality} class dimension does not match RGB.")
    return reference_ids, reference_labels, [item[2] for item in outputs]


def score_predictions(labels, probabilities):
    predictions = probabilities.argmax(axis=1)
    _, _, class_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=np.arange(probabilities.shape[1]),
        zero_division=0,
    )
    top_k = np.argpartition(probabilities, -min(5, probabilities.shape[1]), axis=1)
    top5 = np.mean(
        np.any(top_k[:, -min(5, probabilities.shape[1]):] == labels[:, None], axis=1)
    )
    return {
        "top1": float(np.mean(predictions == labels)),
        "top5": float(top5),
        "macro_f1": float(class_f1.mean()),
        "weighted_f1": float(precision_recall_fscore_support(
            labels, predictions, average="weighted", zero_division=0
        )[2]),
    }, predictions


def bootstrap_top1_ci(labels, predictions, seed=42, replicates=1000):
    rng = np.random.default_rng(seed)
    scores = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = rng.integers(0, len(labels), size=len(labels))
        scores[index] = np.mean(labels[sample] == predictions[sample])
    lower, upper = np.quantile(scores, [0.025, 0.975])
    return {"lower": float(lower), "upper": float(upper), "replicates": replicates}


def tune_weights(labels, probabilities):
    """Search the simplex in 0.1 steps; no test labels enter this function."""
    best = None
    for weights_int in itertools.product(range(GRID_DENOMINATOR + 1), repeat=3):
        if sum(weights_int) != GRID_DENOMINATOR:
            continue
        weights = np.asarray(weights_int, dtype=np.float64) / GRID_DENOMINATOR
        combined = sum(weight * values for weight, values in zip(weights, probabilities))
        metrics, _ = score_predictions(labels, combined)
        key = (metrics["top1"], metrics["macro_f1"], metrics["top5"])
        if best is None or key > best["key"]:
            best = {"weights": weights, "metrics": metrics, "key": key}
    if best is None:
        raise RuntimeError("The fusion weight search produced no candidates.")
    return best


def write_predictions(output_dir, stem, sample_ids, labels, probabilities, split):
    metrics, predictions = score_predictions(labels, probabilities)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = pd.DataFrame({
        "sample_id": sample_ids,
        "clip_id": sample_ids,
        "class_id": labels,
        "y_true": labels,
        "prediction": predictions,
        "y_pred": predictions,
        "confidence": probabilities.max(axis=1),
    })
    source_predictions = output_dir / "predictions_rgb.csv"
    if source_predictions.is_file():
        sources = pd.read_csv(source_predictions, dtype={"sample_id": str})
        if not np.array_equal(sources["sample_id"].astype(str).to_numpy(), sample_ids):
            raise ValueError(f"RGB prediction CSV does not align with probability outputs in {output_dir}.")
        for column in ("video_path", "gloss_sequence"):
            if column in sources:
                records[column] = sources[column]
    records.to_csv(output_dir / f"predictions_{stem}.csv", index=False)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=np.arange(probabilities.shape[1]),
        zero_division=0,
    )
    pd.DataFrame({
        "class_id": np.arange(probabilities.shape[1]),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    }).to_csv(output_dir / f"per_class_{stem}.csv", index=False)
    np.savez_compressed(
        output_dir / f"probabilities_{stem}.npz",
        sample_ids=np.asarray(sample_ids, dtype=str),
        labels=np.asarray(labels, dtype=np.int64),
        probabilities=probabilities.astype(np.float32),
    )
    matrix = confusion_matrix(labels, predictions, labels=np.arange(probabilities.shape[1]))
    np.save(output_dir / f"confusion_matrix_{stem}.npy", matrix)
    figure, axis = plt.subplots(figsize=(10, 8))
    axis.imshow(matrix, cmap="Blues", aspect="auto")
    axis.set(title=f"{stem} confusion matrix", xlabel="Predicted class", ylabel="True class")
    figure.tight_layout()
    figure.savefig(output_dir / f"confusion_matrix_{stem}.png", dpi=160)
    plt.close(figure)
    result = {"modality": stem, "split": split, "samples": len(labels), **metrics}
    result["top1_ci95"] = bootstrap_top1_ci(labels, predictions)
    (output_dir / f"metrics_{stem}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-results-dir", type=Path, default=Path("results/val"))
    parser.add_argument("--test-results-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/fusion_weights.json"))
    args = parser.parse_args()

    sample_ids, labels, probabilities = load_aligned_predictions(args.val_results_dir)
    best = tune_weights(labels, probabilities)
    weights = best["weights"]
    result = {
        "method": "validation probability-level grid search",
        "grid_step": 0.1,
        "validation_samples": len(labels),
        "modalities": list(MODALITIES),
        "weights": dict(zip(MODALITIES, map(float, weights))),
        "validation_metrics": best["metrics"],
        "selection_rule": "top1, then macro-F1, then top5",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.test_results_dir is not None:
        test_ids, test_labels, test_probabilities = load_aligned_predictions(args.test_results_dir)
        test_combined = sum(weight * values for weight, values in zip(weights, test_probabilities))
        test_result = write_predictions(
            args.test_results_dir,
            "late_fusion",
            test_ids,
            test_labels,
            test_combined,
            "test",
        )
        test_result["weights"] = result["weights"]
        (args.test_results_dir / "metrics_late_fusion.json").write_text(
            json.dumps(test_result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(test_result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
