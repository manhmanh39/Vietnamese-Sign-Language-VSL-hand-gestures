#!/usr/bin/env python3
"""
scripts/training/train_phase5b_multistream.py
Phase 5B: Multi-Stream Anatomical ST-GCN on VieSign-10K (420 classes).
Streams:
  1. Body Stream (33 pose landmarks, 33x33 pose adjacency)
  2. Left-Hand Stream (21 landmarks, 21x21 hand adjacency)
  3. Right-Hand Stream (21 landmarks, 21x21 hand adjacency)
  4. Motion Stream (75 landmarks x 4 channels [vx, vy, ax, ay], 75x75 adjacency)
Fusion ablations:
  - concat
  - gated
  - attn (Cross-Stream Multi-Head Self-Attention)
  - attn_bal_ls005 (Cross-Stream Attention + Balanced Softmax + LS 0.05)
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
from torch.utils.data import DataLoader, TensorDataset

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.training.train_skeleton_stgcn_v2 import STGCNBlock, build_anatomical_adjacency
from scripts.training.train_skeleton_stgcn_dg import augment_and_normalize
from scripts.training.train_phase5a_imbalance import gpu_spatial_augment

SKEL_MANIFEST = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
ISLR_MANIFEST = ROOT / "data" / "processed" / "islr_manifest.csv"
CKPT_DIR = ROOT / "checkpoints_phase5b"
REPORTS_DIR = ROOT / "reports"
LOG_DIR = REPORTS_DIR / "phase5b_logs"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def _norm_adj(A: np.ndarray) -> torch.Tensor:
    deg = A.sum(axis=1)
    d_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    return torch.from_numpy(d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :])


def build_pose_adj() -> torch.Tensor:
    A = np.eye(33, dtype=np.float32)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
        (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
        (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
    ]
    for u, v in edges:
        A[u, v] = A[v, u] = 1.0
    return _norm_adj(A)


def build_hand_adj() -> torch.Tensor:
    A = np.eye(21, dtype=np.float32)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ]
    for u, v in edges:
        A[u, v] = A[v, u] = 1.0
    return _norm_adj(A)


class StreamEncoder(nn.Module):
    def __init__(self, in_c: int, adj: torch.Tensor, out_dim: int = 128):
        super().__init__()
        self.b1 = STGCNBlock(in_c, 64, adj, dropout=0.2)
        self.b2 = STGCNBlock(64, out_dim, adj, dropout=0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b2(self.b1(x))
        return h.mean(dim=(1, 2))  # [B, out_dim]


class MultiStreamSTGCN(nn.Module):
    def __init__(self, num_classes: int = 420, fusion_type: str = "attn", stream_dim: int = 128):
        super().__init__()
        self.fusion_type = fusion_type
        self.body_enc = StreamEncoder(3, build_pose_adj(), stream_dim)
        self.lh_enc = StreamEncoder(3, build_hand_adj(), stream_dim)
        self.rh_enc = StreamEncoder(3, build_hand_adj(), stream_dim)
        self.motion_enc = StreamEncoder(4, build_anatomical_adjacency(), stream_dim)

        if fusion_type == "concat":
            self.fuse = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(stream_dim * 4, 256),
                nn.LayerNorm(256),
                nn.GELU(),
            )
        elif fusion_type == "gated":
            self.gate = nn.Linear(stream_dim * 4, 4)
            self.fuse = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(stream_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
            )
        elif fusion_type == "attn":
            self.cross_attn = nn.MultiheadAttention(stream_dim, num_heads=4, dropout=0.2, batch_first=True)
            self.attn_norm = nn.LayerNorm(stream_dim)
            self.fuse = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(stream_dim * 2, 256),
                nn.LayerNorm(256),
                nn.GELU(),
            )
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

        self.head_w = nn.Parameter(torch.randn(num_classes, 256) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, 75, 7] -> (x, y, vis, vx, vy, ax, ay)
        f_body = self.body_enc(x[:, :, :33, :3])
        f_lh = self.lh_enc(x[:, :, 33:54, :3])
        f_rh = self.rh_enc(x[:, :, 54:75, :3])
        f_mot = self.motion_enc(x[:, :, :, 3:7])

        if self.fusion_type == "concat":
            z = self.fuse(torch.cat([f_body, f_lh, f_rh, f_mot], dim=-1))
        elif self.fusion_type == "gated":
            cat = torch.cat([f_body, f_lh, f_rh, f_mot], dim=-1)
            w = F.softmax(self.gate(cat), dim=-1)  # [B, 4]
            tokens = torch.stack([f_body, f_lh, f_rh, f_mot], dim=1)  # [B, 4, D]
            pooled = (tokens * w.unsqueeze(-1)).sum(dim=1)
            z = self.fuse(pooled)
        else:  # attn
            tokens = torch.stack([f_body, f_lh, f_rh, f_mot], dim=1)  # [B, 4, D]
            att, _ = self.cross_attn(tokens, tokens, tokens)
            tokens = self.attn_norm(tokens + att)
            z = self.fuse(torch.cat([tokens.mean(dim=1), tokens.max(dim=1).values], dim=-1))

        h = F.normalize(z, dim=-1)
        w = F.normalize(self.head_w, dim=-1)
        return 16.0 * (h @ w.t())


def run_exp(
    name: str,
    fusion_type: str,
    use_bal_softmax: bool,
    label_smoothing: float,
    seed: int,
    X_tr: torch.Tensor, y_tr: torch.Tensor,
    X_va: torch.Tensor, y_va: torch.Tensor,
    train_class_counts: np.ndarray,
    device: torch.device,
    epochs: int = 60,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Four independent encoders retain more activations than the single-stream
    # Phase 5A.2 model; 32 fits an RTX 3060 12 GB reliably.
    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=16, shuffle=True)
    model = MultiStreamSTGCN(num_classes=420, fusion_type=fusion_type).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    log_prior = torch.log(torch.tensor(np.maximum(train_class_counts, 1), dtype=torch.float32, device=device))

    best_score, best_va_top1, best_va_f1, best_ep = -1.0, 0.0, 0.0, 0
    ckpt_path = CKPT_DIR / f"phase5b_{name}_seed{seed}_best.pt"
    t0 = time.time()
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = gpu_spatial_augment(xb.to(device)), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            if use_bal_softmax:
                loss = F.cross_entropy(logits + log_prior.unsqueeze(0), yb, label_smoothing=label_smoothing)
            else:
                loss = F.cross_entropy(logits, yb, label_smoothing=label_smoothing)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_preds = model(X_va.to(device)).argmax(1).cpu().numpy()
        va_top1 = float((va_preds == y_va.numpy()).mean())
        _, _, va_f1, _ = precision_recall_fscore_support(y_va.numpy(), va_preds, average="macro", zero_division=0)
        score = 0.5 * va_top1 + 0.5 * float(va_f1)
        history.append({"epoch": ep, "lr": opt.param_groups[0]["lr"], "val_top1": va_top1, "val_macro_f1": float(va_f1), "selection_score": score})
        if score > best_score:
            best_score, best_va_top1, best_va_f1, best_ep = score, va_top1, float(va_f1), ep
            torch.save({
                "epoch": ep, "config": name, "fusion_type": fusion_type, "seed": seed,
                "use_bal_softmax": use_bal_softmax, "label_smoothing": label_smoothing,
                "model_state_dict": model.state_dict(), "val_top1": va_top1, "val_macro_f1": float(va_f1),
            }, ckpt_path)

    train_sec = round(time.time() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    pd.DataFrame(history).to_csv(LOG_DIR / f"{name}_seed{seed}.csv", index=False)

    return {
        "config": name, "fusion_type": fusion_type, "seed": seed, "best_epoch": best_ep,
        "val_top1": round(best_va_top1, 6), "val_macro_f1": round(best_va_f1, 6),
        "train_time_sec": train_sec, "peak_vram_mb": peak_vram_mb, "checkpoint": str(ckpt_path),
    }


def evaluate_checkpoint(run: Dict, X_te: torch.Tensor, y_te: torch.Tensor, train_counts: Dict[int, int], te_signers: np.ndarray, device: torch.device) -> Dict:
    """The only function which reads the held-out test split; call after validation selection."""
    model = MultiStreamSTGCN(num_classes=420, fusion_type=run["fusion_type"]).to(device)
    model.load_state_dict(torch.load(run["checkpoint"], map_location=device, weights_only=False)["model_state_dict"])
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        logits = model(X_te.to(device)).cpu()
    inf_ms = round((time.time() - t0) * 1000 / len(y_te), 3)
    probs, y_np = F.softmax(logits, dim=1).numpy(), y_te.numpy()
    preds = probs.argmax(1)
    rare = np.array([train_counts.get(int(c), 0) <= 5 for c in y_np])
    _, _, f1, _ = precision_recall_fscore_support(y_np, preds, average="macro", zero_division=0)
    signer = pd.DataFrame({"signer_id": te_signers, "correct": (preds == y_np).astype(int)})
    return {**run,
        "test_top1": round(float((preds == y_np).mean()), 6),
        "test_top3": round(float(np.mean([y_np[i] in np.argpartition(probs[i], -3)[-3:] for i in range(len(y_np))])), 6),
        "test_top5": round(float(np.mean([y_np[i] in np.argpartition(probs[i], -5)[-5:] for i in range(len(y_np))])), 6),
        "test_macro_f1": round(float(f1), 6),
        "rare_class_acc_le5": round(float((preds[rare] == y_np[rare]).mean()), 4),
        "freq_class_acc_gt5": round(float((preds[~rare] == y_np[~rare]).mean()), 4),
        "inf_ms_per_sample": inf_ms,
        "per_signer_test": signer.groupby("signer_id")["correct"].agg(["count", "mean"]).reset_index().to_dict(orient="records"),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Prevent cuDNN from selecting the very large-workspace convolution plan.
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    skel_df = pd.read_csv(SKEL_MANIFEST)
    islr_df = pd.read_csv(ISLR_MANIFEST)[["sample_id", "signer_id"]]
    df = skel_df.merge(islr_df, on="sample_id", how="left")

    def load_split(sp):
        sub = df[df["split"] == sp].reset_index(drop=True)
        arr = np.stack([augment_and_normalize(np.load(ROOT / p)["keypoints"], seq_len=32, is_train=False, aug_mode="none") for p in sub["skeleton_path"]])
        return torch.from_numpy(arr), torch.tensor(sub["class_id"].astype(int).values, dtype=torch.long), sub

    X_tr, y_tr, tr_sub = load_split("train")
    X_va, y_va, _ = load_split("val")

    vc = tr_sub["class_id"].value_counts()
    train_class_counts = np.array([vc.get(c, 1) for c in range(420)], dtype=np.int64)
    tr_counts_dict = vc.to_dict()

    configs = [
        ("concat_ce", "concat", False, 0.1),
        ("gated_ce", "gated", False, 0.1),
        ("attn_ce", "attn", False, 0.1),
        ("attn_bal_ls005", "attn", True, 0.05),
    ]

    ablation_results = []
    for name, ftype, u_bs, ls in configs:
        res = run_exp(name, ftype, u_bs, ls, 42, X_tr, y_tr, X_va, y_va, train_class_counts, device)
        ablation_results.append(res)
        print(f"[{name}] val_top1={res['val_top1']:.4f} val_f1={res['val_macro_f1']:.4f} | {res['train_time_sec']}s | VRAM={res['peak_vram_mb']}MB")

    ranked = sorted(ablation_results, key=lambda x: 0.5 * x["val_top1"] + 0.5 * x["val_macro_f1"], reverse=True)
    top2_names = [ranked[0]["config"], ranked[1]["config"]]
    print(f"\n[Phase 5B] Top-2 configs by validation: {top2_names}. Training seeds 123 and 2024 before the one-time held-out test evaluation...")

    multi_seed = {}
    for name, ftype, u_bs, ls in configs:
        if name not in top2_names:
            continue
        runs = [next(r for r in ablation_results if r["config"] == name)]
        for s in (123, 2024):
            runs.append(run_exp(name, ftype, u_bs, ls, s, X_tr, y_tr, X_va, y_va, train_class_counts, device))
        # Test data is intentionally loaded only after validation-based configuration selection.
        X_te, y_te, te_sub = load_split("test")
        runs = [evaluate_checkpoint(r, X_te, y_te, tr_counts_dict, te_sub["signer_id"].values, device) for r in runs]
        multi_seed[name] = {
            "runs": runs,
            "mean_test_top1": round(float(np.mean([x["test_top1"] for x in runs])), 6),
            "std_test_top1": round(float(np.std([x["test_top1"] for x in runs])), 6),
            "mean_test_f1": round(float(np.mean([x["test_macro_f1"] for x in runs])), 6),
            "mean_rare_acc": round(float(np.mean([x["rare_class_acc_le5"] for x in runs])), 4),
        }

    out = {"protocol": "Ablations use validation only; test is evaluated once after validation selection.", "ablation_seed_42": ablation_results, "top2_val_configs": top2_names, "multi_seed": multi_seed}
    (REPORTS_DIR / "phase5b_multistream_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
