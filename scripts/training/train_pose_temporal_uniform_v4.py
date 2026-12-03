#!/usr/bin/env python3
"""Temporal-normalized Pose TCN v4 with uniform resampling and signer-stratified split."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from scripts.training.train_phase5a_imbalance import gpu_spatial_augment
from scripts.training.train_pose_temporal_transformer import PoseTemporalTCN
from src.preprocessing.hand_keypoint_preprocessing import repair_hand_keypoints

ROOT = Path(__file__).resolve().parents[2]
SKELETON_MANIFEST = ROOT / "data/processed/skeleton_viesign10k/skeleton_viesign10k_manifest.csv"
ISLR_MANIFEST = ROOT / "data/processed/islr_manifest.csv"
OUT_DIR = ROOT / "research_checkpoints/pose_temporal_uniform_v4_handfix"
REPORT_DIR = ROOT / "research_reports/pose_temporal_uniform_v4_handfix"


def uniform_normalize(kp, seq_len=32, repair_hand_visibility=False):
    kp = np.nan_to_num(kp.astype(np.float32), nan=0.0)
    if len(kp) == 0:
        return np.zeros((seq_len, 75, 7), dtype=np.float32)
    if repair_hand_visibility:
        kp = repair_hand_keypoints(kp)
    indices = np.linspace(0, len(kp) - 1, seq_len)
    low = np.floor(indices).astype(int)
    high = np.ceil(indices).astype(int)
    alpha = (indices - low)[:, None, None]
    kp = kp[low] * (1 - alpha) + kp[high] * alpha

    vis = kp[:, :, 2:3]
    kp[:, :, :2] = np.where(vis > 0.1, kp[:, :, :2], 0.0)
    mid_sh = 0.5 * (kp[:, 11:12, :2] + kp[:, 12:13, :2])
    sh_w = np.maximum(np.linalg.norm(kp[:, 11:12, :2] - kp[:, 12:13, :2], axis=-1, keepdims=True), 0.05)
    kp[:, :33, :2] = (kp[:, :33, :2] - mid_sh) / sh_w
    for offset in (33, 54):
        wrist = kp[:, offset:offset + 1, :2]
        span = np.maximum(np.linalg.norm(kp[:, offset + 9:offset + 10, :2] - wrist, axis=-1, keepdims=True), 0.03)
        kp[:, offset:offset + 21, :2] = (kp[:, offset:offset + 21, :2] - wrist) / span
    xy = kp[:, :, :2]
    vel = np.zeros_like(xy)
    vel[1:] = xy[1:] - xy[:-1]
    acc = np.zeros_like(xy)
    acc[1:] = vel[1:] - vel[:-1]
    return np.concatenate([xy, vis, vel, acc], axis=-1).astype(np.float32, copy=False)


def load_features(df):
    values = [
        uniform_normalize(
            np.load(ROOT / p)["keypoints"], repair_hand_visibility=True
        )
        for p in df["skeleton_path"]
    ]
    return torch.from_numpy(np.stack(values)).float()


def metrics(probabilities, labels):
    predictions = probabilities.argmax(dim=1)
    top = probabilities.topk(5, dim=1).indices
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels.numpy(),
        predictions.numpy(),
        labels=np.arange(probabilities.shape[1]),
        average="macro",
        zero_division=0,
    )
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skeleton-manifest", type=Path, default=SKELETON_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--spatial-augmentation", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    skeleton_manifest = args.skeleton_manifest
    if not skeleton_manifest.is_absolute():
        skeleton_manifest = ROOT / skeleton_manifest
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    report_dir = args.report_dir
    if not report_dir.is_absolute():
        report_dir = ROOT / report_dir

    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    skeleton = pd.read_csv(skeleton_manifest)
    train_df = skeleton[skeleton["split"] == "train"].reset_index(drop=True)
    val_df = skeleton[skeleton["split"] == "val"].reset_index(drop=True)
    test_df = skeleton[skeleton["split"] == "test"].reset_index(drop=True)

    x_train = load_features(train_df); y_train = torch.tensor(train_df["class_id"].astype(int).to_numpy(), dtype=torch.long)
    x_val = load_features(val_df); y_val = torch.tensor(val_df["class_id"].astype(int).to_numpy(), dtype=torch.long)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
    model = PoseTemporalTCN(num_classes=420).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    counts = torch.bincount(y_train, minlength=420).float().clamp_min(1)
    log_prior = counts.log().to(device)

    output_dir.mkdir(parents=True, exist_ok=True); report_dir.mkdir(parents=True, exist_ok=True)
    variant = "spatial_aug_" if args.spatial_augmentation else ""
    best_path = output_dir / f"pose_temporal_uniform_v4_{variant}seed{args.seed}_best.pt"
    best_score = -1.0; stale = 0; history = []

    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train(); loss_sum = 0.0
        for features, labels in train_loader:
            features = features.to(device, non_blocking=True); labels = labels.to(device, non_blocking=True)
            if args.spatial_augmentation:
                visible = features[:, :, :, 2:3] > 0.1
                augmented = gpu_spatial_augment(features)
                xy = augmented[:, :, :, :2].masked_fill(~visible, 0.0)
                velocity = torch.zeros_like(xy)
                velocity[:, 1:] = xy[:, 1:] - xy[:, :-1]
                acceleration = torch.zeros_like(xy)
                acceleration[:, 1:] = velocity[:, 1:] - velocity[:, :-1]
                features = torch.cat(
                    [xy, features[:, :, :, 2:3], velocity, acceleration], dim=-1
                )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(features)
                loss = F.cross_entropy(logits + log_prior[None, :], labels, label_smoothing=0.05)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            loss_sum += float(loss.detach()) * len(labels)
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            val_logits = model(x_val.to(device)).float().cpu()
        val_metrics = metrics(val_logits.softmax(dim=1), y_val)
        score = 0.5 * val_metrics["top1"] + 0.5 * val_metrics["macro_f1"]
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_df), "validation": val_metrics, "validation_score": round(score, 6)})
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
        if score > best_score:
            best_score = score; stale = 0
            torch.save(
                {
                    "architecture": "Pose Temporal TCN uniform v4",
                    "augmentation": (
                        "spatial" if args.spatial_augmentation else "none"
                    ),
                    "seed": args.seed,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "validation_score": score,
                    "hand_keypoints_repaired": True,
                },
                best_path,
            )
        else:
            stale += 1
        if stale >= args.patience:
            break

    test_metrics = None
    if args.test:
        x_test = load_features(test_df); y_test = torch.tensor(test_df["class_id"].astype(int).to_numpy(), dtype=torch.long)
        model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=False)["model_state_dict"])
        model.eval(); logits = []
        with torch.inference_mode():
            for start in range(0, len(x_test), args.batch_size):
                logits.append(model(x_test[start:start+args.batch_size].to(device)).float().cpu())
        test_logits = torch.cat(logits)
        test_metrics = metrics(test_logits.softmax(dim=1), y_test)

    result = {
        "architecture":"Pose Temporal TCN with uniform 32-frame resampling",
        "seed":args.seed,
        "augmentation":"rotation/scale/translation/noise" if args.spatial_augmentation else "none",
        "skeleton_manifest":str(skeleton_manifest.relative_to(ROOT)) if skeleton_manifest.is_relative_to(ROOT) else str(skeleton_manifest),
        "data":{"train":len(train_df),"validation":len(val_df),"test":len(test_df),"classes":420},
        "training":{"epochs_completed":len(history),"train_seconds":round(time.perf_counter()-started,2),"batch_size":args.batch_size,"test_used_for_selection":False,"test_evaluated":args.test},
        "validation":torch.load(best_path,map_location="cpu",weights_only=False)["val_metrics"],
        "validation_score":round(best_score,6),
        "test":test_metrics,
        "checkpoint":str(best_path.relative_to(ROOT)) if best_path.is_relative_to(ROOT) else str(best_path),
        "checkpoint_sha256":sha256(best_path),
        "history":history,
    }
    report = report_dir / f"pose_temporal_uniform_v4_{variant}seed{args.seed}.json"
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="history"},ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()
