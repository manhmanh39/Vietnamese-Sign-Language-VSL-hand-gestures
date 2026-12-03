#!/usr/bin/env python3
"""Validation-only temperature calibration for the frozen RGB+Pose ensemble."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support

from scripts.evaluation.evaluate_uniform_pose_rgb_ensemble import collect_pose_logits
from scripts.training.train_pose_temporal_uniform_v4 import load_features

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/processed/skeleton_viesign10k/skeleton_viesign10k_manifest.csv"
RGB_CACHE = ROOT / "data/processed/fusion_feature_cache.pt"
OUT = ROOT / "research_reports/uniform_pose_rgb_ensemble/calibrated_fusion.json"
RGB_WEIGHT = 0.6


def metrics(probabilities, labels):
    predictions = probabilities.argmax(dim=1)
    top = probabilities.topk(5, dim=1).indices
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels.numpy(),
        predictions.numpy(),
        average="macro",
        zero_division=0,
    )
    return {
        "top1": round(float((predictions == labels).float().mean()), 6),
        "top3": round(float((top[:, :3] == labels[:, None]).any(dim=1).float().mean()), 6),
        "top5": round(float((top == labels[:, None]).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def score(result):
    return 0.5 * result["top1"] + 0.5 * result["macro_f1"]


def fit_temperature(logits, labels):
    log_temperature = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature], lr=0.1, max_iter=50, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = F.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(0.05, 20.0))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_logits(frame, cache, labels, splits, device):
    indices = np.flatnonzero(splits == frame["split"].iloc[0].replace("validation", "val"))
    if not torch.equal(labels[indices], torch.tensor(frame["class_id"].astype(int).to_numpy())):
        raise ValueError(f"Cached RGB labels do not align with {frame['split'].iloc[0]} manifest.")
    features = load_features(frame.reset_index(drop=True))
    pose_logits = collect_pose_logits(features, device)
    return cache["rgb_logits"].float()[indices], pose_logits, labels[indices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--candidate",
        choices=("uncalibrated_probability", "calibrated_probability", "calibrated_logit"),
    )
    parser.add_argument("--rgb-temperature", type=float)
    parser.add_argument("--pose-temperature", type=float)
    parser.add_argument("--report", type=Path, default=OUT)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = pd.read_csv(MANIFEST)
    cache = torch.load(RGB_CACHE, map_location="cpu", weights_only=False)
    labels = cache["labels"].long()
    splits = np.asarray(cache["splits"])
    split_name = "val" if args.split == "validation" else "test"
    frame = manifest.loc[manifest["split"].eq(split_name)].reset_index(drop=True)
    rgb_logits, pose_logits, split_labels = get_logits(
        frame, cache, labels, splits, device
    )

    if args.split == "validation":
        if args.candidate or args.rgb_temperature is not None or args.pose_temperature is not None:
            raise ValueError("Candidate and temperatures are only accepted for test evaluation.")
        rgb_temperature = fit_temperature(rgb_logits, split_labels)
        pose_temperature = fit_temperature(pose_logits, split_labels)
        candidates = {
            "uncalibrated_probability": (
                RGB_WEIGHT * rgb_logits.softmax(dim=1)
                + (1.0 - RGB_WEIGHT) * pose_logits.softmax(dim=1)
            ),
            "calibrated_probability": (
                RGB_WEIGHT * (rgb_logits / rgb_temperature).softmax(dim=1)
                + (1.0 - RGB_WEIGHT) * (pose_logits / pose_temperature).softmax(dim=1)
            ),
            "calibrated_logit": (
                RGB_WEIGHT * rgb_logits / rgb_temperature
                + (1.0 - RGB_WEIGHT) * pose_logits / pose_temperature
            ).softmax(dim=1),
        }
        results = {
            name: {"metrics": metrics(probabilities, split_labels), "score": None}
            for name, probabilities in candidates.items()
        }
        for result in results.values():
            result["score"] = round(score(result["metrics"]), 6)
        selected = max(
            results,
            key=lambda name: (
                results[name]["score"],
                results[name]["metrics"]["top1"],
                name == "uncalibrated_probability",
            ),
        )
        report = {
            "protocol": {
                "split": "VieSign-10K validation",
                "selection_metric": "0.5 * Top-1 + 0.5 * Macro-F1",
                "temperature_fit_split": "validation",
                "test_used_for_selection": False,
                "test_evaluated": False,
                "rgb_pose_weight": [RGB_WEIGHT, 1.0 - RGB_WEIGHT],
            },
            "data": {"samples": len(frame), "classes": 420},
            "temperatures": {
                "rgb": round(rgb_temperature, 6),
                "pose": round(pose_temperature, 6),
            },
            "candidates": results,
            "selected_candidate": selected,
            "validation_score_gain_over_uncalibrated": round(
                results[selected]["score"] - results["uncalibrated_probability"]["score"],
                6,
            ),
            "checkpoints": {
                "pose": [
                    "research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed42_best.pt",
                    "research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed123_best.pt",
                ],
                "rgb_cache_sha256": sha256(RGB_CACHE),
            },
        }
    else:
        if not args.candidate:
            raise ValueError("Choose the validation-selected candidate for test evaluation.")
        if args.candidate == "uncalibrated_probability":
            rgb_temperature = 1.0
            pose_temperature = 1.0
        elif args.rgb_temperature and args.pose_temperature:
            rgb_temperature = args.rgb_temperature
            pose_temperature = args.pose_temperature
        else:
            raise ValueError("Both validation-selected temperatures are required.")
        if rgb_temperature <= 0 or pose_temperature <= 0:
            raise ValueError("Temperatures must be positive.")
        if args.candidate == "calibrated_probability":
            probabilities = (
                RGB_WEIGHT * (rgb_logits / rgb_temperature).softmax(dim=1)
                + (1.0 - RGB_WEIGHT) * (pose_logits / pose_temperature).softmax(dim=1)
            )
        else:
            probabilities = (
                RGB_WEIGHT * rgb_logits / rgb_temperature
                + (1.0 - RGB_WEIGHT) * pose_logits / pose_temperature
            ).softmax(dim=1)
        report = {
            "protocol": {
                "split": "VieSign-10K frozen test",
                "candidate_selected_on_validation": args.candidate,
                "test_used_for_selection": False,
                "test_evaluated_once": True,
                "rgb_pose_weight": [RGB_WEIGHT, 1.0 - RGB_WEIGHT],
            },
            "data": {"samples": len(frame), "classes": 420},
            "temperatures": {
                "rgb": round(rgb_temperature, 6),
                "pose": round(pose_temperature, 6),
            },
            "metrics": metrics(probabilities, split_labels),
            "checkpoints": {
                "pose": [
                    "research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed42_best.pt",
                    "research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed123_best.pt",
                ],
                "rgb_cache_sha256": sha256(RGB_CACHE),
            },
        }

    report_path = args.report
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
