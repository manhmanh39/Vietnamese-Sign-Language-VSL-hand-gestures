#!/usr/bin/env python3
"""
scripts/training/train_fusion.py
Trains and evaluates Multimodal RGB + Skeleton Fusion on VieSign-10K (420 classes)
using the exact signer-independent splits from EXP001 (train=2962, val=893, test=920).

Baselines evaluated on the exact same test split:
  1. RGB-only: checkpoints_combined_resnet50/sign_model_best.pt (TransferVSLClassifier)
  2. Skeleton-only: checkpoints_skeleton/skeleton_bilstm_best.pt (SkeletonBiLSTM)
  3. Late Fusion: alpha * P_rgb + (1 - alpha) * P_skel (alpha tuned on val)
  4. Cross-Modal Attention Fusion: CrossModalFusionVSL (trained on RTX 3060)
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.training.train_sign_recognition_model import sample_video_frames
from scripts.training.train_skeleton_islr import load_mediapipe_npz
from src.models.fusion.fusion import CrossModalFusionVSL


RGB_MANIFEST = ROOT / "data" / "processed" / "islr_manifest.csv"
SKEL_MANIFEST = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
DEFAULT_RGB_CKPT = ROOT / "checkpoints_combined_resnet50" / "sign_model_best.pt"
DEFAULT_SKEL_CKPT = ROOT / "checkpoints_skeleton" / "skeleton_bilstm_best.pt"
OUT_CKPT_DIR = ROOT / "checkpoints_fusion"
REPORTS_DIR = ROOT / "reports"
CACHE_PATH = ROOT / "data" / "processed" / "fusion_feature_cache.pt"


def load_paired_manifest() -> pd.DataFrame:
    rgb_df = pd.read_csv(RGB_MANIFEST)
    skel_df = pd.read_csv(SKEL_MANIFEST)
    merged = rgb_df.merge(skel_df, on="sample_id", suffixes=("_rgb", "_skel"))
    assert len(merged) == len(rgb_df) == len(skel_df), (
        f"Manifest mismatch: rgb={len(rgb_df)}, skel={len(skel_df)}, merged={len(merged)}"
    )
    assert (merged["split_rgb"] == merged["split_skel"]).all(), "Split mismatch between RGB and Skeleton!"
    assert (merged["class_id_rgb"] == merged["class_id_skel"]).all(), "class_id mismatch between RGB and Skeleton!"
    merged["split"] = merged["split_rgb"]
    merged["class_id"] = merged["class_id_rgb"].astype(int)
    return merged


def compute_metrics(logits: torch.Tensor, labels: np.ndarray) -> Dict[str, float]:
    probs = F.softmax(logits, dim=1).numpy()
    preds = probs.argmax(axis=1)
    top1 = float((preds == labels).mean())
    top3_idx = np.argsort(probs, axis=1)[:, -3:]
    top5_idx = np.argsort(probs, axis=1)[:, -5:]
    top3 = float(np.mean([labels[i] in top3_idx[i] for i in range(len(labels))]))
    top5 = float(np.mean([labels[i] in top5_idx[i] for i in range(len(labels))]))
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    return {
        "top1": round(top1, 6),
        "top3": round(top3, 6),
        "top5": round(top5, 6),
        "macro_precision": round(float(prec), 6),
        "macro_recall": round(float(rec), 6),
        "macro_f1": round(float(f1), 6),
    }


def extract_all_features(
    df: pd.DataFrame,
    model: CrossModalFusionVSL,
    device: torch.device,
    force_reextract: bool = False,
) -> Dict[str, torch.Tensor]:
    if CACHE_PATH.exists() and not force_reextract:
        print(f"[Fusion] Loading cached modality features from {CACHE_PATH} ...")
        cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
        if len(cache["labels"]) == len(df):
            return cache

    print(f"[Fusion] Extracting RGB (512-d) + Skeleton (256-d) features for {len(df)} paired samples on {device} ...")
    model.eval()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    rgb_feats, skel_feats = [], []
    rgb_logits_list, skel_logits_list = [], []
    labels, splits = [], []

    t0 = time.time()
    batch_rgb, batch_skel = [], []
    batch_size = 32

    def flush_batch():
        if not batch_rgb:
            return
        x_rgb = torch.stack(batch_rgb).to(device)
        x_skel = torch.stack(batch_skel).to(device)
        with torch.no_grad():
            r_ctx = model.extract_rgb_context(x_rgb)
            s_ctx = model.extract_skel_context(x_skel)
            r_log = model.rgb_backbone.classifier(r_ctx)
            s_log = model.skel_backbone.head(s_ctx)
        rgb_feats.append(r_ctx.cpu())
        skel_feats.append(s_ctx.cpu())
        rgb_logits_list.append(r_log.cpu())
        skel_logits_list.append(s_log.cpu())
        batch_rgb.clear()
        batch_skel.clear()

    for idx, row in df.iterrows():
        v_path = str(ROOT / row["video_path"])
        frames = sample_video_frames(v_path, num_frames=16, frame_size=224, is_train=False)
        frames_norm = (frames.astype(np.float32) / 255.0 - mean) / std
        t_rgb = torch.from_numpy(frames_norm).permute(0, 3, 1, 2)

        s_path = ROOT / row["skeleton_path_skel"] if "skeleton_path_skel" in row else ROOT / row["skeleton_path"]
        kp = load_mediapipe_npz(s_path, seq_len=32, is_train=False)
        t_skel = torch.from_numpy(kp)

        batch_rgb.append(t_rgb)
        batch_skel.append(t_skel)
        labels.append(int(row["class_id"]))
        splits.append(str(row["split"]))

        if len(batch_rgb) == batch_size:
            flush_batch()
            if len(labels) % 640 == 0:
                print(f"  processed {len(labels)}/{len(df)} samples ({time.time()-t0:.1f}s)")

    flush_batch()
    cache = {
        "rgb_feats": torch.cat(rgb_feats, dim=0),
        "skel_feats": torch.cat(skel_feats, dim=0),
        "rgb_logits": torch.cat(rgb_logits_list, dim=0),
        "skel_logits": torch.cat(skel_logits_list, dim=0),
        "labels": torch.tensor(labels, dtype=torch.long),
        "splits": splits,
    }
    torch.save(cache, CACHE_PATH)
    print(f"[Fusion] Saved feature cache to {CACHE_PATH} in {time.time()-t0:.1f}s")
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb_checkpoint", type=Path, default=DEFAULT_RGB_CKPT)
    parser.add_argument("--skeleton_checkpoint", type=Path, default=DEFAULT_SKEL_CKPT)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force_reextract", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    OUT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_paired_manifest()
    ckpt_rgb = torch.load(args.rgb_checkpoint, map_location="cpu", weights_only=False)
    class_to_idx = ckpt_rgb["class_to_idx"]
    num_classes = int(ckpt_rgb["num_classes"])

    model = CrossModalFusionVSL(
        num_classes=num_classes,
        rgb_checkpoint=args.rgb_checkpoint,
        skel_checkpoint=args.skeleton_checkpoint,
        freeze_backbones=True,
    ).to(device)

    cache = extract_all_features(df, model, device, force_reextract=args.force_reextract)
    splits = np.array(cache["splits"])
    tr_mask = splits == "train"
    va_mask = splits == "val"
    te_mask = splits == "test"

    y_all = cache["labels"]
    y_tr, y_va, y_te = y_all[tr_mask], y_all[va_mask], y_all[te_mask]

    # 1. Baseline evaluations on exact test split (n=920)
    rgb_test_metrics = compute_metrics(cache["rgb_logits"][te_mask], y_te.numpy())
    skel_test_metrics = compute_metrics(cache["skel_logits"][te_mask], y_te.numpy())

    # 2. Late Fusion (tune alpha on val)
    best_alpha, best_va_top1 = 0.5, -1.0
    rgb_p_va = F.softmax(cache["rgb_logits"][va_mask], dim=1)
    skel_p_va = F.softmax(cache["skel_logits"][va_mask], dim=1)
    for alpha in np.linspace(0.0, 1.0, 21):
        p_va = alpha * rgb_p_va + (1.0 - alpha) * skel_p_va
        acc = float((p_va.argmax(1) == y_va).float().mean())
        if acc > best_va_top1:
            best_va_top1 = acc
            best_alpha = float(alpha)

    rgb_p_te = F.softmax(cache["rgb_logits"][te_mask], dim=1)
    skel_p_te = F.softmax(cache["skel_logits"][te_mask], dim=1)
    late_probs_te = best_alpha * rgb_p_te + (1.0 - best_alpha) * skel_p_te
    late_test_metrics = compute_metrics(torch.log(late_probs_te.clamp_min(1e-8)), y_te.numpy())

    # 3. Train CrossModalFusionVSL head on RTX 3060
    tr_ds = TensorDataset(cache["rgb_feats"][tr_mask], cache["skel_feats"][tr_mask], y_tr)
    va_ds = TensorDataset(cache["rgb_feats"][va_mask], cache["skel_feats"][va_mask], y_va)
    te_ds = TensorDataset(cache["rgb_feats"][te_mask], cache["skel_feats"][te_mask], y_te)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc = -1.0
    best_epoch = 0
    ckpt_out = OUT_CKPT_DIR / "fusion_viesign10k_best.pt"
    log_lines = [
        f"=== CrossModalFusionVSL Training Log ===",
        f"Device: {device}, Train={len(tr_ds)}, Val={len(va_ds)}, Test={len(te_ds)}, Classes={num_classes}",
        f"RGB Ckpt: {args.rgb_checkpoint}",
        f"Skel Ckpt: {args.skeleton_checkpoint}",
    ]

    t_train_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss, tr_ok, tr_tot = 0.0, 0, 0
        for r_b, s_b, y_b in tr_loader:
            r_b, s_b, y_b = r_b.to(device), s_b.to(device), y_b.to(device)
            # Feature-space Gaussian noise + modality dropout regularization
            r_in = r_b + 0.02 * torch.randn_like(r_b)
            s_in = s_b + 0.02 * torch.randn_like(s_b)
            optimizer.zero_grad()
            logits = model.forward_from_features(r_in, s_in)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * y_b.size(0)
            tr_ok += (logits.argmax(1) == y_b).sum().item()
            tr_tot += y_b.size(0)
        scheduler.step()

        model.eval()
        va_loss, va_ok, va_tot = 0.0, 0, 0
        with torch.no_grad():
            for r_b, s_b, y_b in va_loader:
                r_b, s_b, y_b = r_b.to(device), s_b.to(device), y_b.to(device)
                logits = model.forward_from_features(r_b, s_b)
                va_loss += criterion(logits, y_b).item() * y_b.size(0)
                va_ok += (logits.argmax(1) == y_b).sum().item()
                va_tot += y_b.size(0)
        va_acc = va_ok / va_tot
        line = (
            f"Epoch {ep:02d}/{args.epochs} | "
            f"train_loss={tr_loss/tr_tot:.4f} train_acc={tr_ok/tr_tot:.4f} | "
            f"val_loss={va_loss/va_tot:.4f} val_acc={va_acc:.4f}"
        )
        log_lines.append(line)
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = ep
            torch.save({
                "epoch": ep,
                "model_state_dict": model.state_dict(),
                "num_classes": num_classes,
                "class_to_idx": class_to_idx,
                "rgb_checkpoint": str(args.rgb_checkpoint),
                "skeleton_checkpoint": str(args.skeleton_checkpoint),
                "val_acc": best_val_acc,
            }, ckpt_out)

    train_time = time.time() - t_train_start

    # Evaluate best saved fusion checkpoint on test set
    best_ckpt = torch.load(ckpt_out, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()
    test_logits_list = []
    with torch.no_grad():
        for r_b, s_b, _ in te_loader:
            r_b, s_b = r_b.to(device), s_b.to(device)
            test_logits_list.append(model.forward_from_features(r_b, s_b).cpu())
    fusion_logits_te = torch.cat(test_logits_list, dim=0)
    fusion_test_metrics = compute_metrics(fusion_logits_te, y_te.numpy())

    # Update checkpoint with test_metrics
    best_ckpt["test_metrics"] = fusion_test_metrics
    torch.save(best_ckpt, ckpt_out)

    summary = {
        "train_samples": int(tr_mask.sum()),
        "val_samples": int(va_mask.sum()),
        "test_samples": int(te_mask.sum()),
        "num_classes": num_classes,
        "best_fusion_epoch": best_epoch,
        "best_fusion_val_acc": round(best_val_acc, 6),
        "fusion_train_time_sec": round(train_time, 2),
        "late_fusion_alpha": best_alpha,
        "rgb_only_test": rgb_test_metrics,
        "skeleton_only_test": skel_test_metrics,
        "late_fusion_test": late_test_metrics,
        "cross_modal_fusion_test": fusion_test_metrics,
        "checkpoint": str(ckpt_out),
    }

    log_lines.append("")
    log_lines.append("=== Final Test Evaluation (n=920, identical split) ===")
    log_lines.append(json.dumps(summary, indent=2, ensure_ascii=False))
    (REPORTS_DIR / "fusion_experiment_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    (REPORTS_DIR / "fusion_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
