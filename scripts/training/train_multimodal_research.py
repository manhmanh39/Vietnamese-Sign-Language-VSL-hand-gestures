#!/usr/bin/env python3
"""Frozen RGB/skeleton probability fusion benchmark with validation-only tuning."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/fusion_feature_cache.pt"
MANIFEST = ROOT / "data/processed/islr_manifest.csv"
OUT_DIR = ROOT / "research_checkpoints/multimodal"
REPORT_DIR = ROOT / "research_reports/multimodal"


def metrics(probabilities, labels):
    predictions = probabilities.argmax(dim=1)
    top = probabilities.topk(5, dim=1).indices
    labels_np = labels.numpy()
    pred_np = predictions.numpy()
    _, _, macro_f1, _ = precision_recall_fscore_support(labels_np, pred_np, average="macro", zero_division=0)
    return {
        "top1": round(float((predictions == labels).float().mean()), 6),
        "top3": round(float((top[:, :3] == labels[:, None]).any(dim=1).float().mean()), 6),
        "top5": round(float((top == labels[:, None]).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    rgb_logits = cache["rgb_logits"].float()
    skel_logits = cache["skel_logits"].float()
    labels = cache["labels"].long()
    splits = np.asarray(cache["splits"])

    val_mask = torch.from_numpy(splits == "val")
    test_mask = torch.from_numpy(splits == "test")
    rgb_val = F.softmax(rgb_logits[val_mask], dim=1)
    skel_val = F.softmax(skel_logits[val_mask], dim=1)
    y_val = labels[val_mask]

    candidates = []
    for rgb_weight in np.linspace(0.0, 1.0, 101):
        probabilities = rgb_weight * rgb_val + (1.0 - rgb_weight) * skel_val
        result = metrics(probabilities, y_val)
        score = 0.5 * result["top1"] + 0.5 * result["macro_f1"]
        candidates.append((float(score), float(rgb_weight), result, probabilities))
    _, best_weight, val_metrics, _ = max(candidates, key=lambda item: item[0])

    test_metrics = None
    test_latency = None
    test_per_signer = None
    test_per_class = None
    started = time.perf_counter()
    if args.test:
        rgb_test = F.softmax(rgb_logits[test_mask], dim=1)
        skel_test = F.softmax(skel_logits[test_mask], dim=1)
        probabilities = best_weight * rgb_test + (1.0 - best_weight) * skel_test
        y_test = labels[test_mask]
        test_metrics = metrics(probabilities, y_test)
        test_latency = 1000.0 * (time.perf_counter() - started) / len(y_test)

        predictions = probabilities.argmax(dim=1).numpy()
        y_np = y_test.numpy()
        precision, recall, f1, support = precision_recall_fscore_support(y_np, predictions, labels=np.arange(420), zero_division=0)
        test_per_class = {str(i): {"precision": round(float(precision[i]), 6), "recall": round(float(recall[i]), 6), "f1": round(float(f1[i]), 6), "support": int(support[i])} for i in range(420)}

        manifest = pd.read_csv(MANIFEST)
        test_manifest = manifest[manifest["split"] == "test"].reset_index(drop=True)
        if "signer_id" in test_manifest:
            signer_correct = pd.DataFrame({"signer_id": test_manifest["signer_id"].astype(str).tolist(), "correct": (predictions == y_np).astype(float)})
            test_per_signer = signer_correct.groupby("signer_id")["correct"].agg(["count", "mean"]).reset_index().rename(columns={"mean": "accuracy"}).to_dict("records")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT_DIR / f"frozen_probability_fusion_seed{args.seed}.pt"
    torch.save({"architecture": "validation-tuned frozen RGB+STGCN late fusion", "seed": args.seed, "rgb_weight": best_weight, "skeleton_weight": 1.0 - best_weight, "rgb_checkpoint": "checkpoints_combined_resnet50/sign_model_best.pt", "skel_checkpoint": "checkpoints_skeleton/skeleton_stgcn_v2_best.pt", "val_metrics": val_metrics, "num_classes": 420}, checkpoint)

    score = 0.5 * val_metrics["top1"] + 0.5 * val_metrics["macro_f1"]
    result = {
        "architecture": "Frozen RGB + frozen ST-GCN probability late fusion",
        "seed": args.seed,
        "weight_selection": {"rgb_weight": best_weight, "skeleton_weight": 1.0 - best_weight, "criterion": "0.5 top1 + 0.5 macro_f1"},
        "data": {"dataset": "VieSign-10K", "train": int((splits == "train").sum()), "validation": int(val_mask.sum()), "test": int(test_mask.sum()), "classes": 420},
        "validation": val_metrics,
        "validation_score": round(score, 6),
        "test": test_metrics,
        "test_latency_ms_per_sample": test_latency,
        "test_per_signer": test_per_signer,
        "test_per_class": test_per_class,
        "test_was_used_for_selection": False,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": sha256(checkpoint),
    }
    report_path = REPORT_DIR / f"frozen_probability_fusion_seed{args.seed}.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "test_per_class"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
