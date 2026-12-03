#!/usr/bin/env python3
"""Reproducible held-out-split evaluation for released VSL inference models."""
import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.training.train_sign_recognition_model import TransferVSLClassifier, sample_video_frames
from scripts.training.train_skeleton_stgcn_v2 import AnatomicalSTGCN
from scripts.training.train_skeleton_stgcn_dg import augment_and_normalize
from scripts.training.train_pose_temporal_transformer import PoseTemporalTCN
from scripts.training.train_pose_temporal_uniform_v4 import uniform_normalize
from src.models.fusion.fusion import CrossModalFusionVSL

MEAN = np.array([.485, .456, .406], np.float32).reshape(1, 1, 3)
STD = np.array([.229, .224, .225], np.float32).reshape(1, 1, 3)

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def local_path(value):
    """Resolve a manifest path and fail rather than silently scoring black frames."""
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path

def validate_inputs(df, modality, checkpoint):
    """Guard against the common causes of meaningless held-out metrics."""
    if df.empty:
        raise ValueError("The requested split has no samples.")
    if df.sample_id.duplicated().any():
        raise ValueError("Merged manifest contains duplicate sample_id values.")
    if not df.class_id.between(0, 419).all():
        raise ValueError("class_id must be in the released 0..419 label space.")
    required = ["video_path"] if modality == "rgb" else ["skeleton_path_skel"]
    if modality == "fusion":
        required = ["video_path", "skeleton_path_skel"]
    for column in required:
        missing = [value for value in df[column] if not local_path(value).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} required {column} asset(s) are absent; refusing to evaluate "
                f"with fallback/zero inputs. First missing: {missing[0]}"
            )
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

def validate_checkpoint_labels(checkpoint_data, labels):
    declared = checkpoint_data.get("num_classes")
    if declared is not None and int(declared) != 420:
        raise ValueError(f"Checkpoint declares {declared} classes, expected 420.")
    mapping = checkpoint_data.get("class_to_idx")
    if mapping is not None:
        values = sorted(int(value) for value in mapping.values())
        if values != list(range(len(values))) or len(values) != 420:
            raise ValueError("Checkpoint class_to_idx is not a contiguous 420-class mapping.")
    if labels and (min(labels) < 0 or max(labels) >= 420):
        raise ValueError("Manifest labels are outside checkpoint output range.")

def rgb_tensor(video, n=16, size=224):
    x = sample_video_frames(str(video), n, size, is_train=False).astype(np.float32)
    return torch.from_numpy((x / 255.0 - MEAN) / STD).permute(0, 3, 1, 2)

def pad_skeleton(path, length=32):
    x = np.nan_to_num(np.load(path)["keypoints"].astype(np.float32), nan=0.0)
    if len(x) < length: x = np.concatenate([x, np.zeros((length-len(x), 75, 3), np.float32)])
    return x[:length]

def build(modality, ckpt, device):
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    if modality == "rgb":
        model = TransferVSLClassifier(int(d["num_classes"]), int(d.get("hidden_dim", 256)), 0.0, d.get("backbone", "resnet50"))
    elif modality == "skeleton": model = AnatomicalSTGCN(420, 7)
    elif modality == "pose_tcn": model = PoseTemporalTCN(420)
    elif modality == "fusion": model = CrossModalFusionVSL(420)
    else: raise ValueError(modality)
    model.load_state_dict({k: v.float() for k, v in d["model_state_dict"].items()}, strict=True)
    return model.to(device).eval(), d

def metrics(y, logits):
    prob = F.softmax(torch.cat(logits), 1).numpy(); pred = prob.argmax(1)
    y = np.asarray(y); p, r, f, support = precision_recall_fscore_support(y, pred, labels=np.arange(prob.shape[1]), zero_division=0)
    return prob, pred, {"top1": float((pred == y).mean()), "top5": float(np.mean([v in np.argsort(row)[-5:] for v, row in zip(y, prob)])), "macro_f1": float(f.mean()), "weighted_f1": float(precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)[2])}, p, r, f, support

def bootstrap_top1_ci(y_true, y_pred, seed, replicates=1000):
    """Percentile bootstrap interval for top-1 accuracy on the evaluated split."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("Bootstrap inputs must be non-empty arrays with matching shapes.")
    rng = np.random.default_rng(seed)
    scores = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = rng.integers(0, y_true.size, size=y_true.size)
        scores[index] = np.mean(y_true[sample] == y_pred[sample])
    lower, upper = np.quantile(scores, [0.025, 0.975])
    return {"lower": float(lower), "upper": float(upper), "replicates": replicates}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--modality", choices=["rgb", "skeleton", "pose_tcn", "fusion"], required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--limit", type=int, default=0, help="Debug-only cap; never use for reported metrics.")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be positive.")
    if args.limit < 0:
        ap.error("--limit cannot be negative.")
    set_seed(args.seed); args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    rgb = pd.read_csv(ROOT / "data/processed/islr_manifest.csv")
    skel = pd.read_csv(ROOT / "data/processed/skeleton_viesign10k/skeleton_viesign10k_manifest.csv")
    df = rgb.merge(skel[["sample_id", "skeleton_path"]], on="sample_id", suffixes=("", "_skel"))
    df = df[df["split"] == args.split].reset_index(drop=True)
    if args.limit: df = df.iloc[:args.limit].copy()
    validate_inputs(df, args.modality, args.checkpoint)
    model, ckpt = build(args.modality, args.checkpoint, device)
    validate_checkpoint_labels(ckpt, df.class_id.astype(int).tolist())
    labels, logits, rows, times = [], [], [], []
    for start in range(0, len(df), args.batch_size):
        b = df.iloc[start:start+args.batch_size]; labels.extend(b.class_id.astype(int)); rows.extend(b.to_dict("records"))
        t0 = time.perf_counter()
        with torch.inference_mode():
            if args.modality in ("rgb", "fusion"):
                x = torch.stack([rgb_tensor(local_path(r.video_path)) for r in b.itertuples()]).to(device)
            if args.modality == "rgb": out = model(x)
            elif args.modality == "skeleton":
                features = [
                    augment_and_normalize(
                        np.load(local_path(row.skeleton_path_skel))["keypoints"],
                        32,
                        False,
                        "none",
                        repair_hand_visibility=bool(
                            ckpt.get("hand_keypoints_repaired", False)
                        ),
                    )
                    for row in b.itertuples()
                ]
                x = torch.from_numpy(np.stack(features)).to(device)
                out = model(x)
            elif args.modality == "pose_tcn":
                features = [
                    uniform_normalize(
                        np.load(local_path(row.skeleton_path_skel))["keypoints"],
                        32,
                        repair_hand_visibility=bool(
                            ckpt.get("hand_keypoints_repaired", False)
                        ),
                    )
                    for row in b.itertuples()
                ]
                x = torch.from_numpy(np.stack(features)).to(device)
                out = model(x)
            else:
                s = torch.from_numpy(np.stack([pad_skeleton(local_path(r.skeleton_path_skel)) for r in b.itertuples()])).to(device); out = model(x, s)
        if device.type == "cuda": torch.cuda.synchronize()
        times.append((time.perf_counter()-t0)*1000/len(b)); logits.append(out.cpu())
    prob, pred, summary, p, r, f, sup = metrics(labels, logits)
    summary.update({"modality": args.modality, "checkpoint": str(args.checkpoint), "split": args.split, "samples": len(df), "seed": args.seed, "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None, "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "latency_ms_per_sample": float(np.mean(times)), "parameters": int(sum(p.numel() for p in model.parameters())), "checkpoint_val_acc": ckpt.get("val_acc"), "top1_ci95": bootstrap_top1_ci(labels, pred, args.seed)})
    stem = args.modality
    pd.DataFrame({"class_id": np.arange(len(p)), "precision": p, "recall": r, "f1": f, "support": sup}).to_csv(args.output_dir / f"per_class_{stem}.csv", index=False)
    records = pd.DataFrame(rows)[["sample_id", "video_path", "class_id", "gloss_sequence"]].copy()
    records["clip_id"] = records["sample_id"]
    records["y_true"] = records["class_id"]
    records["prediction"] = pred
    records["y_pred"] = pred
    records["confidence"] = prob.max(1)
    records.to_csv(args.output_dir / f"predictions_{stem}.csv", index=False)
    np.savez_compressed(
        args.output_dir / f"probabilities_{stem}.npz",
        sample_ids=np.asarray(records["sample_id"].astype(str).tolist(), dtype=str),
        labels=np.asarray(labels, dtype=np.int64),
        probabilities=prob.astype(np.float32),
    )
    cm = confusion_matrix(labels, pred, labels=np.arange(prob.shape[1])); np.save(args.output_dir / f"confusion_matrix_{stem}.npy", cm)
    fig, ax = plt.subplots(figsize=(10, 8)); ax.imshow(cm, cmap="Blues", aspect="auto"); ax.set(title=f"{stem} confusion matrix", xlabel="Predicted class", ylabel="True class"); fig.tight_layout(); fig.savefig(args.output_dir / f"confusion_matrix_{stem}.png", dpi=160); plt.close(fig)
    (args.output_dir / f"metrics_{stem}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == "__main__": main()
