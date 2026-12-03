#!/usr/bin/env python3
"""
scripts/training/train_phase5a_imbalance.py
Phase 5A: Controlled Class-Imbalance experiments on Spatial DG AnatomicalSTGCN baseline.
Tests separately (never tuning on test set):
  1. baseline_ce
  2. class_balanced_sampler (WeightedRandomSampler)
  3. effective_num (Effective Number of Samples weighting, beta=0.99)
  4. balanced_softmax (logits + log(class_freq))
  5. focal_loss (gamma=2.0)
"""

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.training.train_skeleton_stgcn_v2 import AnatomicalSTGCN, NUM_JOINTS
from scripts.training.train_skeleton_stgcn_dg import augment_and_normalize

SKEL_MANIFEST = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
ISLR_MANIFEST = ROOT / "data" / "processed" / "islr_manifest.csv"
CKPT_DIR = ROOT / "checkpoints_phase5a"
REPORTS_DIR = ROOT / "reports"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def gpu_spatial_augment(xb: torch.Tensor) -> torch.Tensor:
    """Vectorized spatial DG on GPU: xb [B, T, 75, 7]."""
    b = xb.size(0)
    device = xb.device
    angles = (torch.rand(b, device=device) * 24.0 - 12.0) * (np.pi / 180.0)
    c, s = torch.cos(angles), torch.sin(angles)
    scale = torch.rand(b, 1, 1, 1, device=device) * 0.2 + 0.9
    shift = torch.rand(b, 1, 1, 2, device=device) * 0.08 - 0.04

    xy = xb[:, :, :, :2]
    x_rot = xy[..., 0] * c[:, None, None] - xy[..., 1] * s[:, None, None]
    y_rot = xy[..., 0] * s[:, None, None] + xy[..., 1] * c[:, None, None]
    xy_aug = torch.stack([x_rot, y_rot], dim=-1) * scale + shift
    xy_aug = xy_aug + torch.randn_like(xy_aug) * 0.012

    vel = torch.zeros_like(xy_aug)
    vel[:, 1:] = xy_aug[:, 1:] - xy_aug[:, :-1]
    acc = torch.zeros_like(xy_aug)
    acc[:, 1:] = vel[:, 1:] - vel[:, :-1]
    return torch.cat([xy_aug, xb[:, :, :, 2:3], vel, acc], dim=-1)


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce)
    return (((1.0 - pt) ** gamma) * ce).mean()


def run_imbalance_exp(
    mode: str,
    X_tr: torch.Tensor, y_tr: torch.Tensor,
    X_va: torch.Tensor, y_va: torch.Tensor,
    X_te: torch.Tensor, y_te: torch.Tensor,
    class_counts: np.ndarray,
    tr_counts_dict: Dict[int, int],
    te_signers: np.ndarray,
    device: torch.device,
    seed: int = 42,
    epochs: int = 60,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    if mode == "sampler":
        sample_weights = np.array([1.0 / max(1, class_counts[int(y)]) for y in y_tr.numpy()], dtype=np.float64)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(y_tr), replacement=True)
        tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, sampler=sampler)
    else:
        tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

    model = AnatomicalSTGCN(num_classes=420, in_channels=7).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    eff_weights = None
    if mode == "effective_num":
        beta = 0.99
        eff = (1.0 - beta) / (1.0 - np.power(beta, np.maximum(class_counts, 1)))
        eff = eff / eff.mean()
        eff_weights = torch.tensor(eff, dtype=torch.float32, device=device)

    log_prior = torch.log(torch.tensor(np.maximum(class_counts, 1), dtype=torch.float32, device=device))

    best_score, best_va_top1, best_va_f1, best_ep = -1.0, 0.0, 0.0, 0
    ckpt_path = CKPT_DIR / f"phase5a_{mode}_seed{seed}_best.pt"
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = gpu_spatial_augment(xb.to(device)), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            if mode == "effective_num":
                loss = F.cross_entropy(logits, yb, weight=eff_weights, label_smoothing=0.1)
            elif mode == "balanced_softmax":
                loss = F.cross_entropy(logits + log_prior.unsqueeze(0), yb, label_smoothing=0.1)
            elif mode == "focal":
                loss = focal_loss(logits, yb, gamma=2.0)
            else:
                loss = F.cross_entropy(logits, yb, label_smoothing=0.1)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(X_va.to(device)).cpu()
        va_preds = va_logits.argmax(1).numpy()
        va_top1 = float((va_preds == y_va.numpy()).mean())
        _, _, va_f1, _ = precision_recall_fscore_support(y_va.numpy(), va_preds, average="macro", zero_division=0)
        score = 0.5 * va_top1 + 0.5 * float(va_f1)
        if score > best_score:
            best_score = score
            best_va_top1 = va_top1
            best_va_f1 = float(va_f1)
            best_ep = ep
            torch.save({"epoch": ep, "mode": mode, "model_state_dict": model.state_dict(), "val_top1": va_top1, "val_f1": float(va_f1)}, ckpt_path)

    train_sec = round(time.time() - t0, 2)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()
    with torch.no_grad():
        te_logits = model(X_te.to(device)).cpu()
    probs = F.softmax(te_logits, dim=1).numpy()
    preds = probs.argmax(axis=1)
    y_np = y_te.numpy()
    top1 = float((preds == y_np).mean())
    top3 = float(np.mean([y_np[i] in np.argsort(probs[i])[-3:] for i in range(len(y_np))]))
    top5 = float(np.mean([y_np[i] in np.argsort(probs[i])[-5:] for i in range(len(y_np))]))
    p, r, f1, _ = precision_recall_fscore_support(y_np, preds, average="macro", zero_division=0)

    rare_mask = np.array([tr_counts_dict.get(int(c), 0) <= 5 for c in y_np])
    rare_acc = float((preds[rare_mask] == y_np[rare_mask]).mean())
    freq_acc = float((preds[~rare_mask] == y_np[~rare_mask]).mean())

    return {
        "mode": mode,
        "best_epoch": best_ep,
        "val_top1": round(best_va_top1, 6),
        "val_macro_f1": round(best_va_f1, 6),
        "test_top1": round(top1, 6),
        "test_top3": round(top3, 6),
        "test_top5": round(top5, 6),
        "test_macro_f1": round(float(f1), 6),
        "rare_class_acc_le5": round(rare_acc, 4),
        "freq_class_acc_gt5": round(freq_acc, 4),
        "train_time_sec": train_sec,
        "checkpoint": str(ckpt_path),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skel_df = pd.read_csv(SKEL_MANIFEST)
    islr_df = pd.read_csv(ISLR_MANIFEST)[["sample_id", "signer_id"]]
    df = skel_df.merge(islr_df, on="sample_id", how="left")

    def load_split(sp):
        sub = df[df["split"] == sp].reset_index(drop=True)
        arr = np.stack([augment_and_normalize(np.load(ROOT / p)["keypoints"], seq_len=32, is_train=False, aug_mode="none") for p in sub["skeleton_path"]])
        return torch.from_numpy(arr), torch.tensor(sub["class_id"].astype(int).values, dtype=torch.long), sub

    X_tr, y_tr, tr_sub = load_split("train")
    X_va, y_va, _ = load_split("val")
    X_te, y_te, te_sub = load_split("test")

    vc = tr_sub["class_id"].value_counts()
    class_counts = np.array([vc.get(c, 1) for c in range(420)], dtype=np.int64)
    tr_counts_dict = vc.to_dict()

    results = []
    for mode in ("baseline_ce", "sampler", "effective_num", "balanced_softmax", "focal"):
        res = run_imbalance_exp(mode, X_tr, y_tr, X_va, y_va, X_te, y_te, class_counts, tr_counts_dict, te_sub["signer_id"].values, device)
        results.append(res)
        print(f"[{mode}] val_top1={res['val_top1']:.4f} val_f1={res['val_macro_f1']:.4f} | test_top1={res['test_top1']:.4f} test_f1={res['test_macro_f1']:.4f} | rare={res['rare_class_acc_le5']:.4f} freq={res['freq_class_acc_gt5']:.4f} ({res['train_time_sec']}s)")

    (REPORTS_DIR / "phase5a_imbalance_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
if __name__ == "__main__":
    main()
