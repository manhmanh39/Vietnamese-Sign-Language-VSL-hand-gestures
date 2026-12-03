#!/usr/bin/env python3
"""Validation-select and final-test the RGB + three-seed Pose TCN ensemble."""

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support

from scripts.training.train_pose_temporal_transformer import PoseTemporalTCN, load_features, validation_score

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
RGB_CACHE_PATH = ROOT / "data" / "processed" / "fusion_feature_cache.pt"
RGB_CHECKPOINT_PATH = ROOT / "checkpoints_combined_resnet50" / "sign_model_best.pt"
BASELINE_PATH = ROOT / "reports" / "rgb_stgcn_ensemble_eval.json"
CHECKPOINT_PATHS = [
    ROOT / "checkpoints_temporal_transformer" / "tcn" / f"pose_temporal_tcn_seed{seed}_best.pt"
    for seed in (42, 123, 2024)
]
OUTPUT_PATH = ROOT / "reports" / "pose_tcn_ensemble_eval.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(probabilities: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    predictions = probabilities.argmax(dim=1)
    labels_np = labels.numpy()
    predictions_np = predictions.numpy()
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels_np, predictions_np, average="macro", zero_division=0
    )
    top = probabilities.topk(5, dim=1).indices
    return {
        "top1": round(float((predictions == labels).float().mean()), 6),
        "top3": round(float((top[:, :3] == labels[:, None]).any(dim=1).float().mean()), 6),
        "top5": round(float((top == labels[:, None]).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def ensemble_logits(df: pd.DataFrame, device: torch.device, batch_size: int) -> Tuple[torch.Tensor, float]:
    inputs = load_features(df)
    member_logits = []
    started = time.perf_counter()
    for path in CHECKPOINT_PATHS:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = PoseTemporalTCN().to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        batches = []
        with torch.inference_mode():
            for start in range(0, len(inputs), batch_size):
                batches.append(model(inputs[start:start + batch_size].to(device)).float().cpu())
        member_logits.append(torch.cat(batches))
    elapsed_ms = (time.perf_counter() - started) * 1000.0 / len(df)
    return torch.stack(member_logits).mean(dim=0), elapsed_ms


def main() -> None:
    missing = [
        str(path)
        for path in [MANIFEST_PATH, RGB_CACHE_PATH, RGB_CHECKPOINT_PATH, BASELINE_PATH, *CHECKPOINT_PATHS]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError("Required evaluation artifacts are missing: " + ", ".join(missing))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = pd.read_csv(MANIFEST_PATH)
    cache = torch.load(RGB_CACHE_PATH, map_location="cpu", weights_only=False)
    manifest_labels = torch.tensor(manifest["class_id"].astype(int).to_numpy(), dtype=torch.long)
    manifest_splits = manifest["split"].to_numpy()
    if not torch.equal(cache["labels"].long(), manifest_labels) or list(cache["splits"]) != list(manifest_splits):
        raise ValueError("RGB cache labels/splits do not align with the skeleton manifest.")
    rgb_probabilities = cache["rgb_logits"].float().softmax(dim=1)

    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    val_labels = torch.tensor(val_df["class_id"].astype(int).to_numpy(), dtype=torch.long)
    val_logits, val_inference_ms = ensemble_logits(val_df, device, batch_size=256)
    val_skeleton_probabilities = val_logits.softmax(dim=1)
    val_indices = np.flatnonzero(manifest_splits == "val")
    val_rgb_probabilities = rgb_probabilities[val_indices]
    candidates = {
        float(weight): float(weight) * val_rgb_probabilities
        + (1.0 - float(weight)) * val_skeleton_probabilities
        for weight in np.linspace(0.0, 1.0, 21)
    }
    val_metrics = {weight: metrics(probabilities, val_labels) for weight, probabilities in candidates.items()}
    selected_rgb_weight = max(val_metrics, key=lambda weight: validation_score(val_metrics[weight]))

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    current_best_score = validation_score(baseline["validation"])
    selected_score = validation_score(val_metrics[selected_rgb_weight])
    test_metrics = None
    test_inference_ms = None
    test_evaluated = selected_score > current_best_score
    if test_evaluated:
        test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
        test_labels = torch.tensor(test_df["class_id"].astype(int).to_numpy(), dtype=torch.long)
        test_logits, test_inference_ms = ensemble_logits(test_df, device, batch_size=256)
        test_indices = np.flatnonzero(manifest_splits == "test")
        test_probabilities = (
            selected_rgb_weight * rgb_probabilities[test_indices]
            + (1.0 - selected_rgb_weight) * test_logits.softmax(dim=1)
        )
        test_metrics = metrics(test_probabilities, test_labels)

    result = {
        "architecture": "RGB + 3-seed dilated residual Pose Temporal CNN",
        "selection": {
            "criterion": "0.5 * validation top1 + 0.5 * validation macro_f1",
            "rgb_probability_weight": selected_rgb_weight,
            "tcn_probability_weight": 1.0 - selected_rgb_weight,
            "test_used_for_selection": False,
            "test_evaluated": test_evaluated,
        },
        "validation": val_metrics[selected_rgb_weight],
        "validation_tcn_only": metrics(val_skeleton_probabilities, val_labels),
        "validation_inference_ms_per_sample": round(val_inference_ms, 3),
        "test": test_metrics,
        "test_inference_ms_per_sample": round(test_inference_ms, 3) if test_inference_ms is not None else None,
        "baseline_validation": baseline["validation"],
        "data": {
            "samples": len(manifest),
            "classes": int(manifest["class_id"].nunique()),
            "splits": {key: int(value) for key, value in pd.Series(manifest_splits).value_counts().items()},
        },
        "checkpoint_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in CHECKPOINT_PATHS},
        "artifacts_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (MANIFEST_PATH, RGB_CACHE_PATH, RGB_CHECKPOINT_PATH)
        },
        "runtime": {"torch": torch.__version__, "device": str(device)},
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()