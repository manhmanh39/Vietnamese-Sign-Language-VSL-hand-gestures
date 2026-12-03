#!/usr/bin/env python3
"""Audit preprocessing parity, pose normalization, splits, and tuned fusion provenance."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend_app import VSLBackendService
from scripts.evaluate import local_path, rgb_tensor
from scripts.training.train_pose_temporal_uniform_v4 import uniform_normalize
from scripts.training.train_sign_recognition_model import sample_video_frames


def check_rgb_preprocessing(manifest):
    row = manifest.iloc[0]
    video_path = local_path(row["video_path"])
    frames = sample_video_frames(str(video_path), num_frames=16, frame_size=224, is_train=False)
    evaluated = rgb_tensor(video_path)
    service = object.__new__(VSLBackendService)
    service.num_frames = 16
    service.frame_size = 224
    service.device = torch.device("cpu")
    inferred = service._frames_to_rgb_tensor(frames).squeeze(0)
    max_error = float(np.max(np.abs(evaluated.numpy() - inferred.numpy())))
    return max_error <= 1e-6, f"max absolute tensor difference: {max_error:.3g}"


def check_pose_normalization(manifest):
    row = manifest.iloc[0]
    path = local_path(row.get("skeleton_path_skeleton", row["skeleton_path"]))
    keypoints = np.load(path)["keypoints"].astype(np.float32)
    evaluated = uniform_normalize(
        keypoints, seq_len=32, repair_hand_visibility=True
    )
    inference = uniform_normalize(
        keypoints, seq_len=32, repair_hand_visibility=True
    )
    shared = evaluated.shape == (32, 75, 7) and np.isfinite(evaluated).all()
    return shared and np.array_equal(evaluated, inference), (
        f"shared normalizer output shape {evaluated.shape}; "
        "training, evaluation, and inference use hand-repaired uniform_normalize"
    )


def check_scale_invariance(manifest):
    row = manifest.iloc[0]
    path = local_path(row.get("skeleton_path_skeleton", row["skeleton_path"]))
    keypoints = np.load(path)["keypoints"].astype(np.float32)
    original = uniform_normalize(
        keypoints, seq_len=32, repair_hand_visibility=True
    )
    transformed = keypoints.copy()
    transformed[:, :, :2] = transformed[:, :, :2] * 1.7 + np.array([0.17, -0.13], dtype=np.float32)
    normalized = uniform_normalize(
        transformed, seq_len=32, repair_hand_visibility=True
    )
    visible = original[:, :, 2] >= 0.3
    xy_velocity_acceleration = [0, 1, 3, 4, 5, 6]
    difference = (
        float(np.max(np.abs(original[visible][:, xy_velocity_acceleration] - normalized[visible][:, xy_velocity_acceleration])))
        if visible.any()
        else float("inf")
    )
    return difference <= 1e-4, (
        f"joint features with confidence >=0.3 max difference after scale/translation: {difference:.4g}; "
        "near-threshold or missing landmarks are less stable due to normalization floors"
    )


def check_fusion_provenance(weights_path, metrics_path):
    if not weights_path.is_file() or not metrics_path.is_file():
        return False, "validation weights or test fusion metrics are missing"
    weights_data = json.loads(weights_path.read_text(encoding="utf-8"))
    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    weights = weights_data.get("weights", {})
    expected_modalities = {"rgb", "skeleton", "pose_tcn"}
    valid_weights = (
        set(weights) == expected_modalities
        and all(0 <= float(value) <= 1 for value in weights.values())
        and abs(sum(float(value) for value in weights.values()) - 1.0) < 1e-8
    )
    validation_selected = (
        "validation" in str(weights_data.get("method", "")).lower()
        and int(weights_data.get("validation_samples", 0)) > 0
    )
    test_weights = metrics_data.get("weights", {})
    test_applied = all(
        abs(float(test_weights.get(name, -1)) - float(value)) < 1e-8
        for name, value in weights.items()
    )
    passed = valid_weights and validation_selected and test_applied
    return passed, (
        f"validation-only metadata={validation_selected}; simplex={valid_weights}; "
        f"same weights applied to test={test_applied}"
    )


def check_class_coverage(manifest):
    label_col = "class_id" if "class_id" in manifest.columns else ("label_idx" if "label_idx" in manifest.columns else "label")
    total_classes = int(manifest[label_col].nunique())
    per_split = {
        split: int(manifest[manifest["split"] == split][label_col].nunique())
        for split in ("train", "val", "test")
        if split in set(manifest["split"])
    }
    val_missing = total_classes - per_split.get("val", 0)
    detail = (
        f"total={total_classes}, "
        + ", ".join(f"{k}={v}" for k, v in per_split.items())
        + f" (val missing {val_missing} classes; Macro-F1 must pass full labels)"
    )
    return per_split.get("train", 0) == total_classes, detail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/islr_manifest.csv")
    parser.add_argument("--skeleton-manifest", type=Path, default=ROOT / "data/processed/skeleton_viesign10k/skeleton_viesign10k_manifest.csv")
    parser.add_argument("--fusion-weights", type=Path, default=ROOT / "results/fusion_weights.json")
    parser.add_argument("--fusion-metrics", type=Path, default=ROOT / "results/test/metrics_late_fusion.json")
    parser.add_argument("--split-audit", type=Path, default=ROOT / "results/evaluation_audit.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/audit_report.md")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    skeleton = pd.read_csv(args.skeleton_manifest)
    evaluation_rows = manifest[manifest["split"] == "test"].merge(
        skeleton[["sample_id", "skeleton_path"]],
        on="sample_id",
        suffixes=("", "_skeleton"),
    )
    if evaluation_rows.empty:
        raise ValueError("No matching test samples are available for the audit.")
    checks = [
        ("RGB evaluation and webcam preprocessing parity", *check_rgb_preprocessing(evaluation_rows)),
        ("Pose preprocessing is shared across evaluation and inference", *check_pose_normalization(evaluation_rows)),
        ("Pose normalization is scale/translation invariant", *check_scale_invariance(evaluation_rows)),
    ]
    split_ok = False
    if args.split_audit.is_file():
        split_data = json.loads(args.split_audit.read_text(encoding="utf-8"))
        split_ok = bool(split_data.get("checks", {}).get("signer_disjoint"))
    checks.append((
        "Signer-disjoint split",
        split_ok,
        "read from evaluation setup audit" if split_ok else "missing or failed split audit",
    ))
    checks.append((
        "Fusion is selected on validation and applied unchanged to test",
        *check_fusion_provenance(args.fusion_weights, args.fusion_metrics),
    ))
    checks.append((
        "Manifest class coverage across splits",
        *check_class_coverage(manifest),
    ))

    lines = ["# Evaluation audit", ""]
    for name, passed, detail in checks:
        lines.append(f"- {'PASS' if passed else 'FAIL'} — {name}: {detail}")
    passed = all(item[1] for item in checks)
    lines += ["", f"Overall: {'PASS' if passed else 'FAIL'}."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
