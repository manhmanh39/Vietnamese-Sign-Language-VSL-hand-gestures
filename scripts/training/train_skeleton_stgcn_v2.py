#!/usr/bin/env python3
"""
scripts/training/train_skeleton_stgcn_v2.py
Phase 3: True Anatomical ST-GCN on VieSign-10K (420 classes, 75 MediaPipe Holistic landmarks).
Improvements over v1:
  - True anatomical adjacency matrix (pose bones + 21-joint left/right hands + wrist bridges)
  - Signer-invariant root-centering & scale normalization (pose by shoulder width, hands by wrist-MCP span)
  - Temporal velocity (dx, dy) and acceleration (ddx, ddy) -> 7 channels
  - Confidence masking (vis < 0.1) + Cosine Classifier + Label Smoothing
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
OUT_CKPT = ROOT / "checkpoints_skeleton" / "skeleton_stgcn_v2_best.pt"
REPORTS_DIR = ROOT / "reports"

NUM_JOINTS = 75


def build_anatomical_adjacency() -> torch.Tensor:
    A = np.eye(NUM_JOINTS, dtype=np.float32)
    pose_edges = [
        (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
        (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
        (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
    ]
    hand_edges = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ]
    for u, v in pose_edges:
        A[u, v] = A[v, u] = 1.0
    for offset in (33, 54):
        for u, v in hand_edges:
            A[offset + u, offset + v] = A[offset + v, offset + u] = 1.0
    # Wrist bridges: pose 15 <-> left_hand 0 (33), pose 16 <-> right_hand 0 (54)
    A[15, 33] = A[33, 15] = 1.0
    A[16, 54] = A[54, 16] = 1.0

    deg = A.sum(axis=1)
    d_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    A_norm = d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :]
    return torch.from_numpy(A_norm)


def normalize_and_enrich_skeleton(kp: np.ndarray, seq_len: int = 32, is_train: bool = False) -> np.ndarray:
    """kp: (T, 75, 3) -> returns (seq_len, 75, 7) with normalized coords + vel + acc."""
    kp = np.nan_to_num(kp.astype(np.float32), nan=0.0)
    T = kp.shape[0]
    if T == 0:
        return np.zeros((seq_len, NUM_JOINTS, 7), dtype=np.float32)
    if T < seq_len:
        pad = np.zeros((seq_len - T, NUM_JOINTS, 3), dtype=np.float32)
        kp = np.concatenate([kp, pad], axis=0)
    elif T > seq_len:
        start = np.random.randint(0, T - seq_len + 1) if is_train else 0
        kp = kp[start:start + seq_len]

    # Confidence masking
    vis = kp[:, :, 2:3]
    kp[:, :, :2] = np.where(vis > 0.1, kp[:, :, :2], 0.0)

    # Pose normalization (0..32) around mid-shoulder
    mid_sh = 0.5 * (kp[:, 11:12, :2] + kp[:, 12:13, :2])
    sh_w = np.linalg.norm(kp[:, 11:12, :2] - kp[:, 12:13, :2], axis=-1, keepdims=True)
    sh_w = np.maximum(sh_w, 0.05)
    kp[:, :33, :2] = (kp[:, :33, :2] - mid_sh) / sh_w

    # Hand normalization (33..53 and 54..74) around wrist
    for offset in (33, 54):
        wrist = kp[:, offset:offset + 1, :2]
        span = np.linalg.norm(kp[:, offset + 9:offset + 10, :2] - wrist, axis=-1, keepdims=True)
        span = np.maximum(span, 0.03)
        kp[:, offset:offset + 21, :2] = (kp[:, offset:offset + 21, :2] - wrist) / span

    if is_train:
        kp[:, :, :2] += np.random.normal(0, 0.015, size=kp[:, :, :2].shape).astype(np.float32)

    xy = kp[:, :, :2]
    vel = np.zeros_like(xy)
    vel[1:] = xy[1:] - xy[:-1]
    acc = np.zeros_like(xy)
    acc[1:] = vel[1:] - vel[:-1]
    return np.concatenate([xy, vis, vel, acc], axis=-1)  # (seq_len, 75, 7)


class SkeletonV2Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_train: bool = False):
        self.paths = [ROOT / p for p in df["skeleton_path"]]
        self.labels = df["class_id"].astype(int).tolist()
        self.is_train = is_train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        kp = np.load(self.paths[idx])["keypoints"]
        feat = normalize_and_enrich_skeleton(kp, seq_len=32, is_train=self.is_train)
        return torch.from_numpy(feat), self.labels[idx]


class STGCNBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, adj: torch.Tensor, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("adj", adj)
        self.gcn = nn.Linear(in_c, out_c)
        self.tcn = nn.Sequential(
            nn.Conv1d(out_c, out_c, kernel_size=5, padding=2),
            nn.BatchNorm1d(out_c),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = nn.Linear(in_c, out_c) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, C]
        b, t, j, c = x.shape
        xs = torch.einsum("ij,btjc->btic", self.adj, x)
        xs = F.gelu(self.gcn(xs)) + self.res(x)
        # Temporal conv per joint
        xt = xs.permute(0, 2, 3, 1).reshape(b * j, -1, t)
        xt = self.tcn(xt).reshape(b, j, -1, t).permute(0, 3, 1, 2)
        return xt


class AnatomicalSTGCN(nn.Module):
    def __init__(self, num_classes: int = 420, in_channels: int = 7):
        super().__init__()
        adj = build_anatomical_adjacency()
        self.b1 = STGCNBlock(in_channels, 64, adj, dropout=0.2)
        self.b2 = STGCNBlock(64, 128, adj, dropout=0.3)
        self.b3 = STGCNBlock(128, 256, adj, dropout=0.3)
        self.head_w = nn.Parameter(torch.randn(num_classes, 256) * 0.02)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b1(x)
        h = self.b2(h)
        h = self.b3(h)
        return h.mean(dim=(1, 2))  # [B, 256]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = F.normalize(self.extract_features(x), dim=-1)
        w = F.normalize(self.head_w, dim=-1)
        return 16.0 * (feat @ w.t())


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(MANIFEST)
    tr_df = df[df["split"] == "train"]
    va_df = df[df["split"] == "val"]
    te_df = df[df["split"] == "test"]

    tr_loader = DataLoader(SkeletonV2Dataset(tr_df, is_train=True), batch_size=64, shuffle=True, num_workers=4)
    va_loader = DataLoader(SkeletonV2Dataset(va_df, is_train=False), batch_size=64, shuffle=False, num_workers=4)
    te_loader = DataLoader(SkeletonV2Dataset(te_df, is_train=False), batch_size=64, shuffle=False, num_workers=4)

    model = AnatomicalSTGCN(num_classes=420, in_channels=7).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_va, best_ep = -1.0, 0
    t0 = time.time()
    for ep in range(1, 61):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        va_ok, va_tot = 0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                va_ok += (model(xb.to(device)).argmax(1).cpu() == yb).sum().item()
                va_tot += yb.size(0)
        va_acc = va_ok / va_tot
        if va_acc > best_va:
            best_va = va_acc
            best_ep = ep
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_acc": best_va}, OUT_CKPT)

    best = torch.load(OUT_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    model.eval()
    logits_list, labels_list = [], []
    with torch.no_grad():
        for xb, yb in te_loader:
            logits_list.append(model(xb.to(device)).cpu())
            labels_list.append(yb)
    logits = torch.cat(logits_list, dim=0)
    labels = torch.cat(labels_list, dim=0).numpy()
    probs = F.softmax(logits, dim=1).numpy()
    preds = probs.argmax(axis=1)
    top1 = float((preds == labels).mean())
    top3 = float(np.mean([labels[i] in np.argsort(probs[i])[-3:] for i in range(len(labels))]))
    top5 = float(np.mean([labels[i] in np.argsort(probs[i])[-5:] for i in range(len(labels))]))
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)

    res = {
        "arch": "AnatomicalSTGCN_v2",
        "best_epoch": best_ep,
        "best_val_acc": round(best_va, 6),
        "train_time_sec": round(time.time() - t0, 2),
        "test_metrics": {
            "top1": round(top1, 6), "top3": round(top3, 6), "top5": round(top5, 6),
            "macro_precision": round(float(p), 6), "macro_recall": round(float(r), 6), "macro_f1": round(float(f1), 6),
        },
    }
    (REPORTS_DIR / "skeleton_stgcn_v2_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
