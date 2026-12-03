#!/usr/bin/env python3
"""Evaluate the validation-selected RGB + ST-GCN ensemble on the fixed split."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support

from scripts.training.train_skeleton_stgcn_dg import augment_and_normalize
from scripts.training.train_skeleton_stgcn_v2 import AnatomicalSTGCN

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
RGB_MANIFEST_PATH = ROOT / "data" / "processed" / "islr_manifest.csv"
RGB_CACHE_PATH = ROOT / "data" / "processed" / "fusion_feature_cache.pt"
CHECKPOINT_PATHS = [
    ROOT / "checkpoints_phase5a2" / f"phase5a2_C2_bal_softmax_ls005_seed{seed}_best.pt"
    for seed in (42, 123, 2024)
]
OUTPUT_PATH = ROOT / "reports" / "rgb_stgcn_ensemble_eval.json"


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
    topk = probabilities.topk(5, dim=1).indices
    return {
        "top1": round(float((predictions == labels).float().mean()), 6),
        "top3": round(float((topk[:, :3] == labels[:, None]).any(dim=1).float().mean()), 6),
        "top5": round(float((topk == labels[:, None]).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    missing = [str(path) for path in [MANIFEST_PATH, RGB_MANIFEST_PATH, RGB_CACHE_PATH, *CHECKPOINT_PATHS] if not path.exists()]
    if missing:
        raise FileNotFoundError("Required evaluation artifacts are missing: " + ", ".join(missing))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(MANIFEST_PATH)
    rgb_df = pd.read_csv(RGB_MANIFEST_PATH)
    paired = df.merge(rgb_df[["sample_id", "class_id", "split"]], on="sample_id", suffixes=("_skel", "_rgb"))
    if len(paired) != len(df) or len(df) != len(rgb_df):
        raise ValueError("RGB and skeleton manifests do not contain the same sample IDs.")
    if not (paired["class_id_skel"] == paired["class_id_rgb"]).all() or not (paired["split_skel"] == paired["split_rgb"]).all():
        raise ValueError("RGB and skeleton labels or splits do not match.")

    cache = torch.load(RGB_CACHE_PATH, map_location="cpu", weights_only=False)
    labels = torch.tensor(df["class_id"].astype(int).to_numpy(), dtype=torch.long)
    splits = df["split"].to_numpy()
    if not torch.equal(cache["labels"].long(), labels) or list(cache["splits"]) != list(splits):
        raise ValueError("RGB feature cache labels/splits are not aligned with the skeleton manifest.")
    rgb_logits = cache["rgb_logits"].float()
    if rgb_logits.shape != (len(df), 420):
        raise ValueError(f"Expected RGB logits [{len(df)}, 420], got {tuple(rgb_logits.shape)}.")
    rgb_probabilities = F.softmax(rgb_logits, dim=1)

    features = np.stack([
        augment_and_normalize(
            np.load(ROOT / relative_path)["keypoints"],
            seq_len=32,
            is_train=False,
            aug_mode="none",
        )
        for relative_path in df["skeleton_path"]
    ])
    inputs = torch.from_numpy(features)
    seed_logits = []
    for checkpoint_path in CHECKPOINT_PATHS:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = AnatomicalSTGCN(num_classes=420, in_channels=7).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        batches = []
        with torch.inference_mode():
            for start in range(0, len(inputs), args.batch_size):
                batches.append(model(inputs[start:start + args.batch_size].to(device)).cpu())
        seed_logits.append(torch.cat(batches))
    skeleton_probabilities = F.softmax(torch.stack(seed_logits).mean(dim=0), dim=1)

    val_mask = torch.from_numpy(splits == "val")
    test_mask = torch.from_numpy(splits == "test")
    candidates = {
        float(weight): weight * rgb_probabilities + (1.0 - weight) * skeleton_probabilities
        for weight in np.linspace(0.0, 1.0, 21)
    }
    validation_metrics = {
        weight: metrics(probabilities[val_mask], labels[val_mask])
        for weight, probabilities in candidates.items()
    }
    selected_weight = max(
        validation_metrics,
        key=lambda weight: 0.5 * validation_metrics[weight]["top1"]
        + 0.5 * validation_metrics[weight]["macro_f1"],
    )

    result = {
        "selection": {
            "criterion": "0.5 * validation top1 + 0.5 * validation macro_f1",
            "rgb_probability_weight": selected_weight,
            "skeleton_probability_weight": 1.0 - selected_weight,
            "test_used_for_selection": False,
        },
        "validation": validation_metrics[selected_weight],
        "test": metrics(candidates[selected_weight][test_mask], labels[test_mask]),
        "data": {
            "samples": len(df),
            "classes": int(df["class_id"].nunique()),
            "splits": {key: int(value) for key, value in pd.Series(splits).value_counts().items()},
        },
        "artifacts_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in [MANIFEST_PATH, RGB_CACHE_PATH, *CHECKPOINT_PATHS]
        },
        "runtime": {"torch": torch.__version__, "device": str(device)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()