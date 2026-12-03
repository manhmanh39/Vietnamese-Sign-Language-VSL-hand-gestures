#!/usr/bin/env python3
"""
scripts/training/train_skeleton_stgcn_dg.py
Controlled Domain Generalization (DG) experiments for AnatomicalSTGCN_v2 on VieSign-10K.
  - Preloads all 4,775 skeleton NPZs into RAM for fast (~15s/run) GPU training on RTX 3060.
  - Evaluates individual DG augmentations and combined DG on validation set (strictly no test tuning).
  - Runs 3 random seeds (42, 123, 2024) on the best validation configuration.
  - Performs per-signer, class-frequency, and confusion error analysis.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import Dataset, DataLoader

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.training.train_skeleton_stgcn_v2 import AnatomicalSTGCN, NUM_JOINTS
from src.preprocessing.hand_keypoint_preprocessing import repair_hand_keypoints

SKEL_MANIFEST = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
ISLR_MANIFEST = ROOT / "data" / "processed" / "islr_manifest.csv"
CKPT_DIR = ROOT / "checkpoints_skeleton"
REPORTS_DIR = ROOT / "reports"


def augment_and_normalize(
    kp: np.ndarray,
    seq_len: int = 32,
    is_train: bool = False,
    aug_mode: str = "none",
    repair_hand_visibility: bool = False,
) -> np.ndarray:
    kp = np.nan_to_num(kp.astype(np.float32), nan=0.0).copy()
    if repair_hand_visibility:
        kp = repair_hand_keypoints(kp)
    T = kp.shape[0]
    if T == 0:
        return np.zeros((seq_len, NUM_JOINTS, 7), dtype=np.float32)

    # 1. Temporal resampling / cropping
    if is_train and aug_mode in ("temporal", "combined") and T > 4:
        speed = np.random.uniform(0.8, 1.25)
        new_T = max(4, int(round(T * speed)))
        idx = np.linspace(0, T - 1, new_T).astype(int)
        kp = kp[idx]
        T = kp.shape[0]

    if T < seq_len:
        pad = np.zeros((seq_len - T, NUM_JOINTS, 3), dtype=np.float32)
        kp = np.concatenate([kp, pad], axis=0)
    elif T > seq_len:
        start = np.random.randint(0, T - seq_len + 1) if (is_train and aug_mode in ("temporal", "combined")) else 0
        kp = kp[start:start + seq_len]

    # Confidence masking
    vis = kp[:, :, 2:3]
    kp[:, :, :2] = np.where(vis > 0.1, kp[:, :, :2], 0.0)

    # Signer-invariant root-centering & scale normalization
    mid_sh = 0.5 * (kp[:, 11:12, :2] + kp[:, 12:13, :2])
    sh_w = np.maximum(np.linalg.norm(kp[:, 11:12, :2] - kp[:, 12:13, :2], axis=-1, keepdims=True), 0.05)
    kp[:, :33, :2] = (kp[:, :33, :2] - mid_sh) / sh_w

    for offset in (33, 54):
        wrist = kp[:, offset:offset + 1, :2]
        span = np.maximum(np.linalg.norm(kp[:, offset + 9:offset + 10, :2] - wrist, axis=-1, keepdims=True), 0.03)
        kp[:, offset:offset + 21, :2] = (kp[:, offset:offset + 21, :2] - wrist) / span

    # 2. Spatial augmentation (rotation, scale, translation - NO horizontal flip)
    if is_train and aug_mode in ("spatial", "combined"):
        theta = np.deg2rad(np.random.uniform(-12.0, 12.0))
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        scale = np.random.uniform(0.9, 1.1)
        shift = np.random.uniform(-0.04, 0.04, size=(1, 1, 2)).astype(np.float32)
        kp[:, :, :2] = (kp[:, :, :2] @ rot.T) * scale + shift

    # 3. Joint masking & hand-joint dropout
    if is_train and aug_mode in ("joint_mask", "combined"):
        p_pose = np.random.rand(1, 33, 1) > 0.10
        p_hand = np.random.rand(1, 42, 1) > 0.08
        mask = np.concatenate([p_pose, p_hand], axis=1).astype(np.float32)
        kp[:, :, :2] *= mask

    if is_train and aug_mode != "none":
        kp[:, :, :2] += np.random.normal(0, 0.012, size=kp[:, :, :2].shape).astype(np.float32)

    xy = kp[:, :, :2]
    vel = np.zeros_like(xy)
    vel[1:] = xy[1:] - xy[:-1]
    acc = np.zeros_like(xy)
    acc[1:] = vel[1:] - vel[:-1]
    return np.concatenate([xy, vis, vel, acc], axis=-1)


class CachedSkeletonDGDataset(Dataset):
    def __init__(self, kps: List[np.ndarray], labels: List[int], is_train: bool, aug_mode: str):
        self.kps = kps
        self.labels = labels
        self.is_train = is_train
        self.aug_mode = aug_mode

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        feat = augment_and_normalize(
            self.kps[idx],
            seq_len=32,
            is_train=self.is_train,
            aug_mode=self.aug_mode,
            repair_hand_visibility=True,
        )
        return torch.from_numpy(feat), self.labels[idx]


def run_single(
    aug_mode: str,
    seed: int,
    splits_data: Dict,
    device: torch.device,
    epochs: int = 60,
    patience: int = 15,
    save_prefix: str = "",
    evaluate_test: bool = True,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr_loader = DataLoader(CachedSkeletonDGDataset(*splits_data["train"], is_train=True, aug_mode=aug_mode), batch_size=64, shuffle=True)
    va_loader = DataLoader(CachedSkeletonDGDataset(*splits_data["val"], is_train=False, aug_mode="none"), batch_size=64, shuffle=False)
    te_loader = DataLoader(CachedSkeletonDGDataset(*splits_data["test"], is_train=False, aug_mode="none"), batch_size=64, shuffle=False)

    model = AnatomicalSTGCN(num_classes=420, in_channels=7).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_va_acc, best_ep, no_imp = -1.0, 0, 0
    ckpt_path = CKPT_DIR / f"stgcn_dg_{save_prefix or aug_mode}_seed{seed}_best.pt"
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        va_ok, va_tot = 0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                va_ok += (model(xb.to(device)).argmax(1).cpu() == yb).sum().item()
                va_tot += yb.size(0)
        va_acc = va_ok / va_tot
        if va_acc > best_va_acc:
            best_va_acc = va_acc
            best_ep = ep
            no_imp = 0
            torch.save(
                {
                    "epoch": ep,
                    "seed": seed,
                    "aug_mode": aug_mode,
                    "model_state_dict": model.state_dict(),
                    "val_acc": best_va_acc,
                    "hand_keypoints_repaired": True,
                },
                ckpt_path,
            )
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    train_sec = round(time.time() - t0, 2)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    test_metrics = {
        "test_top1": None,
        "test_top3": None,
        "test_top5": None,
        "test_macro_f1": None,
        "inf_ms_per_sample": None,
    }
    preds, labels = [], []
    if evaluate_test:
        t_inf = time.time()
        logits_list, labels_list = [], []
        with torch.no_grad():
            for xb, yb in te_loader:
                logits_list.append(model(xb.to(device)).cpu())
                labels_list.append(yb)
        inf_ms_per_sample = round(
            ((time.time() - t_inf) * 1000.0) / len(splits_data["test"][1]), 3
        )

        logits = torch.cat(logits_list, dim=0)
        labels = torch.cat(labels_list, dim=0).numpy()
        probs = F.softmax(logits, dim=1).numpy()
        preds = probs.argmax(axis=1)
        top1 = float((preds == labels).mean())
        top3 = float(np.mean([labels[i] in np.argsort(probs[i])[-3:] for i in range(len(labels))]))
        top5 = float(np.mean([labels[i] in np.argsort(probs[i])[-5:] for i in range(len(labels))]))
        _, _, f1, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0
        )
        test_metrics = {
            "test_top1": round(top1, 6),
            "test_top3": round(top3, 6),
            "test_top5": round(top5, 6),
            "test_macro_f1": round(float(f1), 6),
            "inf_ms_per_sample": inf_ms_per_sample,
        }

    return {
        "aug_mode": aug_mode,
        "seed": seed,
        "best_epoch": best_ep,
        "val_top1": round(best_va_acc, 6),
        **test_metrics,
        "train_time_sec": train_sec,
        "checkpoint": str(ckpt_path),
        "preds": preds.tolist() if evaluate_test else [],
        "labels": labels.tolist() if evaluate_test else [],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-run", action="store_true")
    parser.add_argument(
        "--aug-mode",
        choices=("none", "temporal", "spatial", "joint_mask", "combined"),
        default="spatial",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--save-prefix", default="handfix_spatial")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skel_df = pd.read_csv(SKEL_MANIFEST)
    islr_df = pd.read_csv(ISLR_MANIFEST)[["sample_id", "signer_id"]]
    df = skel_df.merge(islr_df, on="sample_id", how="left")

    print(f"[DG] Preloading {len(df)} skeleton NPZs into RAM...")
    t0 = time.time()
    splits_data = {}
    split_meta = {}
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp].reset_index(drop=True)
        kps = [np.load(ROOT / p)["keypoints"] for p in sub["skeleton_path"]]
        labels = sub["class_id"].astype(int).tolist()
        splits_data[sp] = (kps, labels)
        split_meta[sp] = sub

    if args.single_run:
        result = run_single(
            aug_mode=args.aug_mode,
            seed=args.seed,
            splits_data=splits_data,
            device=device,
            epochs=args.epochs,
            patience=args.patience,
            save_prefix=args.save_prefix,
            evaluate_test=False,
        )
        summary = {
            key: value
            for key, value in result.items()
            if key not in ("preds", "labels")
        }
        print(json.dumps(summary, indent=2))
        return
    print(f"[DG] Preloaded in {time.time() - t0:.1f}s")

    ablation_modes = ["none", "temporal", "spatial", "joint_mask", "combined"]
    ablation_results = []
    for mode in ablation_modes:
        res = run_single(mode, seed=42, splits_data=splits_data, device=device)
        summary = {k: v for k, v in res.items() if k not in ("preds", "labels")}
        ablation_results.append(summary)
        print(f"  [{mode}] val_top1={summary['val_top1']:.4f} | test_top1={summary['test_top1']:.4f} | test_f1={summary['test_macro_f1']:.4f} | {summary['train_time_sec']}s")

    # Select best augmentation strictly by validation Top-1
    best_mode = max(ablation_results, key=lambda x: x["val_top1"])["aug_mode"]
    print(f"\n[DG] Best validation mode: {best_mode}. Running 3 seeds (42, 123, 2024)...")

    seed_results = []
    best_seed_res = None
    for s in (42, 123, 2024):
        res = run_single(best_mode, seed=s, splits_data=splits_data, device=device, save_prefix=f"best_{best_mode}")
        summary = {k: v for k, v in res.items() if k not in ("preds", "labels")}
        seed_results.append(summary)
        if best_seed_res is None or res["val_top1"] > best_seed_res["val_top1"]:
            best_seed_res = res

    # Error analysis on best_seed_res
    te_df = split_meta["test"].copy()
    te_df["pred"] = best_seed_res["preds"]
    te_df["true"] = best_seed_res["labels"]
    te_df["correct"] = (te_df["pred"] == te_df["true"]).astype(int)
    per_signer = te_df.groupby("signer_id")["correct"].agg(["count", "mean"]).reset_index().to_dict(orient="records")

    tr_counts = split_meta["train"]["class_id"].value_counts().to_dict()
    te_df["train_count"] = te_df["true"].map(lambda c: tr_counts.get(c, 0))
    low_freq_acc = float(te_df[te_df["train_count"] <= 5]["correct"].mean())
    high_freq_acc = float(te_df[te_df["train_count"] > 5]["correct"].mean())

    full_out = {
        "ablation_results": ablation_results,
        "best_val_mode": best_mode,
        "seed_results": seed_results,
        "mean_test_top1": round(float(np.mean([x["test_top1"] for x in seed_results])), 6),
        "std_test_top1": round(float(np.std([x["test_top1"] for x in seed_results])), 6),
        "mean_test_f1": round(float(np.mean([x["test_macro_f1"] for x in seed_results])), 6),
        "error_analysis": {
            "per_signer_test": per_signer,
            "low_freq_class_acc_le5": round(low_freq_acc, 4),
            "high_freq_class_acc_gt5": round(high_freq_acc, 4),
        },
    }
    (REPORTS_DIR / "stgcn_dg_results.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print("\n=== FINAL DG SUMMARY ===")
    print(json.dumps(full_out, indent=2))


if __name__ == "__main__":
    main()
