#!/usr/bin/env python3
"""
scripts/training/train_skeleton_islr.py
Trains and evaluates 3 Skeleton ISLR architectures (MLP, BiLSTM, ST-GCN)
on VieSign-10K skeleton data (MediaPipe Holistic).
"""

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.skeleton.baselines import SkeletonBiLSTM, SimpleSTGCN

# Updated manifest for VieSign-10K skeleton data
MANIFEST = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
CKPT_DIR = ROOT / "checkpoints_skeleton"
REPORTS_DIR = ROOT / "reports"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# MediaPipe Holistic provides 75 landmarks (33 pose + 21 left hand + 21 right hand)
NUM_JOINTS = 75
COORDS = 3  # x, y, z

def load_mediapipe_npz(path: Path, seq_len: int = 32, is_train: bool = False) -> np.ndarray:
    """Load a MediaPipe NPZ file containing a ``keypoints`` array of shape (T, 75, 3).
    Pad or truncate temporally to ``seq_len``. Apply simple augmentation during training.
    """
    data = np.load(path)
    kp = data["keypoints"].astype(np.float32)  # (T, 75, 3)
    T = kp.shape[0]
    if T < seq_len:
        pad = np.zeros((seq_len - T, NUM_JOINTS, COORDS), dtype=np.float32)
        kp = np.concatenate([kp, pad], axis=0)
    elif T > seq_len:
        if is_train:
            start = np.random.randint(0, T - seq_len + 1)
        else:
            start = 0
        kp = kp[start:start + seq_len]
    if is_train:
        # small jitter
        kp += np.random.normal(0, 0.008, size=kp.shape).astype(np.float32)
        mask = (np.random.rand(seq_len, NUM_JOINTS, 1) > 0.05).astype(np.float32)
        kp = kp * mask
    return np.nan_to_num(kp, nan=0.0)

class SkeletonDataset(Dataset):
    def __init__(self, df: pd.DataFrame, seq_len: int = 32, is_train: bool = False):
        self.df = df.reset_index(drop=True)
        self.seq_len = seq_len
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seq = load_mediapipe_npz(ROOT / row["skeleton_path"], self.seq_len, self.is_train)
        # Return tensor, class id, signer id (kept for compatibility)
        return torch.from_numpy(seq), int(row["class_id"]), ""

class SkeletonMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, C] -> mean pool over T
        b, t, j, c = x.shape
        x = x.view(b, t, j * c).mean(dim=1)
        return self.net(x)

class BiLSTMWrapper(nn.Module):
    def __init__(self, num_joints: int, num_classes: int):
        super().__init__()
        # input_dim = joints * coords (75 * 3)
        self.core = SkeletonBiLSTM(input_dim=num_joints * COORDS, num_classes=num_classes, hidden_dim=128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, j, c = x.shape
        return self.core(x.view(b, t, j * c))

def build_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "mlp":
        return SkeletonMLP(NUM_JOINTS * COORDS, num_classes)
    if arch == "bilstm":
        return BiLSTMWrapper(NUM_JOINTS, num_classes)
    if arch == "stgcn":
        return SimpleSTGCN(num_joints=NUM_JOINTS, in_channels=COORDS, num_classes=num_classes, hidden_dim=128)
    raise ValueError(f"Unknown architecture: {arch}")

def train_and_eval(arch: str, df: pd.DataFrame, device: torch.device, epochs: int = 35, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr_df = df[df["split"] == "train"]
    va_df = df[df["split"] == "val"]
    te_df = df[df["split"] == "test"]
    num_classes = int(df["class_id"].nunique())

    tr_loader = DataLoader(SkeletonDataset(tr_df, is_train=True), batch_size=64, shuffle=True, num_workers=4)
    va_loader = DataLoader(SkeletonDataset(va_df, is_train=False), batch_size=64, shuffle=False, num_workers=4)
    te_loader = DataLoader(SkeletonDataset(te_df, is_train=False), batch_size=64, shuffle=False, num_workers=4)

    model = build_model(arch, num_classes).to(device)
    # Class weight balancing
    counts = tr_df["class_id"].value_counts().sort_index().values
    weights = torch.tensor(1.0 / np.maximum(counts, 1), dtype=torch.float32).to(device)
    weights = weights / weights.mean()

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = -1.0
    history = []
    t0 = time.time()
    ckpt_path = CKPT_DIR / f"skeleton_{arch}_best.pt"

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_ok, tr_tot = 0.0, 0, 0
        for xb, yb, _ in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * yb.size(0)
            tr_ok += (logits.argmax(1) == yb).sum().item()
            tr_tot += yb.size(0)
        scheduler.step()

        model.eval()
        va_loss, va_ok, va_tot = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb, _ in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                va_loss += criterion(logits, yb).item() * yb.size(0)
                va_ok += (logits.argmax(1) == yb).sum().item()
                va_tot += yb.size(0)
        va_acc = va_ok / va_tot
        history.append({
            "epoch": ep,
            "train_loss": tr_loss / tr_tot,
            "train_acc": tr_ok / tr_tot,
            "val_loss": va_loss / va_tot,
            "val_acc": va_acc,
        })
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), ckpt_path)

    train_time = time.time() - t0
    pd.DataFrame(history).to_csv(REPORTS_DIR / f"skeleton_{arch}_history.csv", index=False)

    # Evaluate on test set
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    y_true, y_pred, signers = [], [], []
    top3_hits, top5_hits = 0, 0
    with torch.no_grad():
        for xb, yb, sb in te_loader:
            xb = xb.to(device)
            logits = model(xb)
            top5 = torch.topk(logits, k=5, dim=1).indices.cpu().numpy()
            top3_hits += (top5[:, :3] == yb.unsqueeze(1).cpu().numpy()).any(axis=1).sum()
            top5_hits += (top5 == yb.unsqueeze(1).cpu().numpy()).any(axis=1).sum()
            preds = logits.argmax(1).cpu().numpy()
            y_true.extend(yb.cpu().numpy())
            y_pred.extend(preds)
            signers.extend(sb)
    # Compute metrics
    top1 = np.mean(np.array(y_true) == np.array(y_pred))
    top3 = top3_hits / len(y_true)
    top5 = top5_hits / len(y_true)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    # Save per‑class metrics
    per_class = precision_recall_fscore_support(y_true, y_pred, labels=sorted(set(y_true)), zero_division=0)
    per_df = pd.DataFrame({
        "class_id": sorted(set(y_true)),
        "precision": per_class[0],
        "recall": per_class[1],
        "f1": per_class[2],
        "support": per_class[3],
    })
    per_df.to_csv(REPORTS_DIR / f"skeleton_{arch}_per_class.csv", index=False)
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    np.savez(REPORTS_DIR / f"skeleton_{arch}_confusion.npz", cm=cm)

    # Summary report
    summary = {
        "arch": arch,
        "train_samples": len(tr_df),
        "val_samples": len(va_df),
        "test_samples": len(te_df),
        "input_shape": (64, 32, NUM_JOINTS, COORDS),
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "train_time_sec": train_time,
    }
    with open(REPORTS_DIR / f"skeleton_{arch}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train skeleton ISLR models")
    parser.add_argument("--arch", choices=["mlp", "bilstm", "stgcn"], required=True, help="Architecture to train")
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(MANIFEST)
    train_and_eval(args.arch, df, device, epochs=args.epochs)
