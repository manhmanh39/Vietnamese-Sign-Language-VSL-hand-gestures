#!/usr/bin/env python3
"""
scripts/training/train_rgb_improved.py
Phase 2: Improved RGB Generalization on VieSign-10K (420 classes).
Addresses the severe 82.8% train -> 13.15% test overfitting of EXP001 using:
  - L2-normalized Cosine Classifier (reduces class-imbalance & weight-norm bias)
  - Feature-space Mixup (alpha=0.4) + Gaussian noise + strong Dropout (0.5)
  - Label Smoothing (0.1) + AdamW + CosineAnnealingLR
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = ROOT / "data" / "processed" / "fusion_feature_cache.pt"
OUT_CKPT = ROOT / "checkpoints_rgb_improved" / "rgb_improved_best.pt"
OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = ROOT / "reports"


class CosineRGBHead(nn.Module):
    def __init__(self, in_dim: int = 512, hidden_dim: int = 256, num_classes: int = 420, scale: float = 16.0):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.weight = nn.Parameter(torch.randn(num_classes, hidden_dim) * 0.02)
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.normalize(self.proj(x), dim=-1)
        w = F.normalize(self.weight, dim=-1)
        return self.scale * (h @ w.t())


def compute_metrics(logits: torch.Tensor, labels: np.ndarray):
    probs = F.softmax(logits, dim=1).numpy()
    preds = probs.argmax(axis=1)
    top1 = float((preds == labels).mean())
    top3 = float(np.mean([labels[i] in np.argsort(probs[i])[-3:] for i in range(len(labels))]))
    top5 = float(np.mean([labels[i] in np.argsort(probs[i])[-5:] for i in range(len(labels))]))
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"top1": round(top1, 6), "top3": round(top3, 6), "top5": round(top5, 6),
            "macro_precision": round(float(p), 6), "macro_recall": round(float(r), 6), "macro_f1": round(float(f1), 6)}


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    splits = np.array(cache["splits"])
    tr, va, te = splits == "train", splits == "val", splits == "test"

    X_tr, y_tr = cache["rgb_feats"][tr], cache["labels"][tr]
    X_va, y_va = cache["rgb_feats"][va], cache["labels"][va]
    X_te, y_te = cache["rgb_feats"][te], cache["labels"][te]

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
    model = CosineRGBHead(in_dim=512, hidden_dim=256, num_classes=420).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_va, best_ep = -1.0, 0
    t0 = time.time()
    for ep in range(1, 51):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            lam = np.random.beta(0.4, 0.4)
            perm = torch.randperm(xb.size(0), device=device)
            x_mix = lam * xb + (1 - lam) * xb[perm]
            x_mix = x_mix + 0.02 * torch.randn_like(x_mix)
            optimizer.zero_grad()
            logits = model(x_mix)
            loss = lam * criterion(logits, yb) + (1 - lam) * criterion(logits, yb[perm])
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_acc = float((model(X_va.to(device)).argmax(1).cpu() == y_va).float().mean())
        if va_acc > best_va:
            best_va = va_acc
            best_ep = ep
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_acc": best_va}, OUT_CKPT)

    best = torch.load(OUT_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    model.eval()
    with torch.no_grad():
        te_logits = model(X_te.to(device)).cpu()
    metrics = compute_metrics(te_logits, y_te.numpy())
    res = {"best_epoch": best_ep, "best_val_acc": round(best_va, 6), "train_time_sec": round(time.time() - t0, 2), "test_metrics": metrics}
    (REPORTS_DIR / "rgb_improved_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
