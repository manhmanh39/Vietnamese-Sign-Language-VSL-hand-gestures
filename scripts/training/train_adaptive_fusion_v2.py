#!/usr/bin/env python3
"""
scripts/training/train_adaptive_fusion_v2.py
Phase 4: Adaptive Cross-Modal Fusion combining:
  - RGB stream (512-d from EXP001 + CosineRGBHead)
  - Skeleton stream (256-d from AnatomicalSTGCN_v2)
Features:
  - Modality Dropout (randomly drops RGB or Skeleton during training)
  - Confidence-aware Gated Cross-Modal Attention
  - L2-normalized Cosine Classifier + Label Smoothing
  - Fair comparison on exact same 920-sample test split.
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
from torch.utils.data import DataLoader, TensorDataset

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.training.train_skeleton_stgcn_v2 import AnatomicalSTGCN, SkeletonV2Dataset

RGB_CACHE = ROOT / "data" / "processed" / "fusion_feature_cache.pt"
SKEL_MANIFEST = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
STGCN_CKPT = ROOT / "checkpoints_skeleton" / "skeleton_stgcn_v2_best.pt"
RGB_IMP_CKPT = ROOT / "checkpoints_rgb_improved" / "rgb_improved_best.pt"
OUT_CKPT = ROOT / "checkpoints_fusion" / "adaptive_fusion_v2_best.pt"
REPORTS_DIR = ROOT / "reports"


class AdaptiveFusionV2(nn.Module):
    def __init__(self, rgb_dim: int = 512, skel_dim: int = 256, d: int = 256, num_classes: int = 420):
        super().__init__()
        self.rgb_proj = nn.Sequential(nn.Dropout(0.3), nn.Linear(rgb_dim, d), nn.LayerNorm(d), nn.GELU())
        self.skel_proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(skel_dim, d), nn.LayerNorm(d), nn.GELU())
        self.attn = nn.MultiheadAttention(d, num_heads=4, dropout=0.2, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.gate = nn.Sequential(nn.Linear(d * 2, d), nn.Sigmoid())
        self.head_w = nn.Parameter(torch.randn(num_classes, d * 2) * 0.02)

    def forward(self, r_feat: torch.Tensor, s_feat: torch.Tensor, mod_drop: float = 0.0) -> torch.Tensor:
        if self.training and mod_drop > 0:
            b = r_feat.size(0)
            m_r = (torch.rand(b, 1, device=r_feat.device) > mod_drop).float()
            m_s = (torch.rand(b, 1, device=s_feat.device) > mod_drop).float()
            r_feat = r_feat * m_r
            s_feat = s_feat * m_s

        r = self.rgb_proj(r_feat)
        s = self.skel_proj(s_feat)
        tok = torch.stack([r, s], dim=1)
        att, _ = self.attn(tok, tok, tok)
        tok = self.norm(tok + att)
        ra, sa = tok[:, 0], tok[:, 1]
        g = self.gate(torch.cat([ra, sa], dim=-1))
        fused = torch.cat([g * ra + (1 - g) * sa, ra + sa], dim=-1)
        h = F.normalize(fused, dim=-1)
        w = F.normalize(self.head_w, dim=-1)
        return 16.0 * (h @ w.t())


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

    rgb_cache = torch.load(RGB_CACHE, map_location="cpu", weights_only=False)
    splits = np.array(rgb_cache["splits"])
    tr, va, te = splits == "train", splits == "val", splits == "test"

    # Extract AnatomicalSTGCN_v2 256-d features & logits
    df = pd.read_csv(SKEL_MANIFEST)
    stgcn = AnatomicalSTGCN(num_classes=420, in_channels=7).to(device)
    stgcn.load_state_dict(torch.load(STGCN_CKPT, map_location=device, weights_only=False)["model_state_dict"])
    stgcn.eval()

    loader = DataLoader(SkeletonV2Dataset(df, is_train=False), batch_size=64, shuffle=False, num_workers=4)
    s_feats, s_logits = [], []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            f = stgcn.extract_features(xb)
            s_feats.append(f.cpu())
            s_logits.append(stgcn(xb).cpu())
    s_feats = torch.cat(s_feats, dim=0)
    s_logits = torch.cat(s_logits, dim=0)

    r_feats = rgb_cache["rgb_feats"]
    r_logits = rgb_cache["rgb_logits"]
    labels = rgb_cache["labels"]

    # Late Fusion between Improved RGB? Let's use EXP001 logits + STGCN_v2 logits (tune alpha on val)
    best_alpha, best_va = 0.5, -1.0
    rp_va = F.softmax(r_logits[va], dim=1)
    sp_va = F.softmax(s_logits[va], dim=1)
    for alpha in np.linspace(0.0, 1.0, 21):
        acc = float(((alpha * rp_va + (1 - alpha) * sp_va).argmax(1) == labels[va]).float().mean())
        if acc > best_va:
            best_va = acc
            best_alpha = float(alpha)

    late_probs_te = best_alpha * F.softmax(r_logits[te], dim=1) + (1 - best_alpha) * F.softmax(s_logits[te], dim=1)
    late_metrics = compute_metrics(torch.log(late_probs_te.clamp_min(1e-8)), labels[te].numpy())

    # Train AdaptiveFusionV2
    tr_loader = DataLoader(TensorDataset(r_feats[tr], s_feats[tr], labels[tr]), batch_size=64, shuffle=True)
    model = AdaptiveFusionV2().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_fus_va, best_ep = -1.0, 0
    t0 = time.time()
    for ep in range(1, 51):
        model.train()
        for rb, sb, yb in tr_loader:
            rb, sb, yb = rb.to(device), sb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(rb, sb, mod_drop=0.15), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_acc = float((model(r_feats[va].to(device), s_feats[va].to(device)).argmax(1).cpu() == labels[va]).float().mean())
        if va_acc > best_fus_va:
            best_fus_va = va_acc
            best_ep = ep
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_acc": best_fus_va}, OUT_CKPT)

    model.load_state_dict(torch.load(OUT_CKPT, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()
    with torch.no_grad():
        te_logits = model(r_feats[te].to(device), s_feats[te].to(device)).cpu()
    fus_metrics = compute_metrics(te_logits, labels[te].numpy())

    summary = {
        "late_fusion_alpha": best_alpha,
        "late_fusion_test": late_metrics,
        "adaptive_fusion_v2_epoch": best_ep,
        "adaptive_fusion_v2_val_acc": round(best_fus_va, 6),
        "adaptive_fusion_v2_train_sec": round(time.time() - t0, 2),
        "adaptive_fusion_v2_test": fus_metrics,
    }
    (REPORTS_DIR / "adaptive_fusion_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
