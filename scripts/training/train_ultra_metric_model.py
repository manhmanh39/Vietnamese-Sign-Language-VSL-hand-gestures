"""
scripts/training/train_ultra_metric_model.py
Ultra-Optimized VSL Recognition Engine:
1. Multi-Scale Temporal Feature Pyramids (Conv1D + BiGRU + Temporal Self-Attention)
2. Sub-Center ArcCosFace: Multiple subclass centroids per sign gesture to handle signer variations
3. Mixed Sample Regularization (Feature-level CutMix & Temporal Mixup)
4. Ensembled Nearest Neighbor Gallery Retrieval
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from scripts.training.train_sign_recognition_model import CachedVSLDataset


# ==============================================================================
# MULTI-SCALE TEMPORAL PYRAMID ENCODER
# ==============================================================================

class MultiScaleTemporalEncoder(nn.Module):
    def __init__(self, in_dim: int = 2048, hidden_dim: int = 256, embedding_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        # Multi-scale 1D temporal convolutions
        self.conv_short = nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv_long = nn.Conv1d(in_dim, hidden_dim, kernel_size=5, padding=2)

        # Bi-directional GRU
        self.gru = nn.GRU(
            input_size=hidden_dim * 2,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0
        )

        # Multi-head Temporal Attention
        self.attn_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.attn_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

        # Final L2-Normalized Metric Projector
        self.projector = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [Batch, T, in_dim]
        xt = x.permute(0, 2, 1)
        s1 = F.gelu(self.conv_short(xt)).permute(0, 2, 1)
        s2 = F.gelu(self.conv_long(xt)).permute(0, 2, 1)
        temporal_feats = torch.cat([s1, s2], dim=-1)  # [Batch, T, hidden * 2]

        gru_out, _ = self.gru(temporal_feats)  # [Batch, T, hidden * 2]

        # Attention pooling
        a_hidden = F.gelu(self.attn_proj(gru_out))
        scores = self.attn_score(a_hidden)
        weights = F.softmax(scores, dim=1)
        context = torch.sum(gru_out * weights, dim=1)

        embedding = self.projector(context)
        return F.normalize(embedding, p=2, dim=1)


# ==============================================================================
# SUB-CENTER ARCCOSFACE HEAD
# ==============================================================================

class SubCenterArcCosFaceHead(nn.Module):
    """Sub-Center ArcCosFace: Allows K subclasses per gesture to model distinct signers/angles."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        k_subcenters: int = 2,
        s: float = 32.0,
        m_arc: float = 0.25,
        m_cos: float = 0.15
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.k_subcenters = k_subcenters
        self.s = s
        self.m_arc = m_arc
        self.m_cos = m_cos

        # Weight shape: [num_classes * k_subcenters, in_features]
        self.weight = nn.Parameter(torch.FloatTensor(num_classes * k_subcenters, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        # features: [B, in_features]
        norm_w = F.normalize(self.weight, p=2, dim=1)
        cosine_all = F.linear(features, norm_w)  # [B, num_classes * k_subcenters]

        # Reshape to [B, num_classes, k_subcenters] and take max cosine across sub-centers
        b = features.size(0)
        cosine_all = cosine_all.view(b, self.num_classes, self.k_subcenters)
        cosine, _ = torch.max(cosine_all, dim=2)  # [B, num_classes]

        if labels is None:
            return cosine * self.s

        # Apply ArcCos margin to target class
        cosine_clamped = cosine.clamp(-0.99999, 0.99999)
        theta = torch.acos(cosine_clamped)
        target_cosine = torch.cos(theta + self.m_arc) - self.m_cos

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        output = self.s * (one_hot * target_cosine + (1.0 - one_hot) * cosine)
        return output


class UltraVSLModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        feature_dim: int = 2048,
        hidden_dim: int = 256,
        embedding_dim: int = 256,
        k_subcenters: int = 2,
        s: float = 32.0,
        m_arc: float = 0.25,
        m_cos: float = 0.15
    ):
        super().__init__()
        self.encoder = MultiScaleTemporalEncoder(
            in_dim=feature_dim,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            dropout=0.3
        )
        self.head = SubCenterArcCosFaceHead(
            in_features=embedding_dim,
            num_classes=num_classes,
            k_subcenters=k_subcenters,
            s=s,
            m_arc=m_arc,
            m_cos=m_cos
        )

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None):
        emb = self.encoder(x)
        logits = self.head(emb, labels)
        return logits, emb


# ==============================================================================
# PIPELINE
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="VSL_Dataset/training_data_top100")
    parser.add_argument("--output-dir", type=str, default="VSL_Dataset/checkpoints_ultra")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--lr", type=float, default=8e-4)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "class_to_idx.json", "r", encoding="utf-8") as f:
        class_to_idx = json.load(f)

    num_classes = len(class_to_idx)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("==================================================================")
    print(f"TRAINING ULTRA METRIC VSL MODEL (SUB-CENTER ARCCOSFACE - {num_classes} CLASSES)")
    print(f"Hardware: {device} ({torch.cuda.get_device_name(0)})")
    print("==================================================================\n")

    # Load ResNet50
    ckpt_path = Path("/home/embiekhochiu/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth")
    res50 = models.resnet50()
    res50.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    spatial_backbone = nn.Sequential(*list(res50.children())[:-1]).to(device).eval()

    # Datasets
    train_ds = CachedVSLDataset(data_dir / "train_manifest.csv", frame_size=224, is_train=False)
    val_ds = CachedVSLDataset(data_dir / "val_manifest.csv", frame_size=224, is_train=False)
    test_ds = CachedVSLDataset(data_dir / "test_manifest.csv", frame_size=224, is_train=False)

    def extract_all(dataset, name):
        print(f"Pre-extracting {name} ({len(dataset)} clips)...")
        X, y = [], []
        with torch.no_grad():
            for i in range(len(dataset)):
                tensor, label, _ = dataset[i]
                feats = spatial_backbone(tensor.to(device)).flatten(1)
                X.append(feats.cpu())
                y.append(label)
        return torch.stack(X).to(device), torch.tensor(y, dtype=torch.long, device=device)

    X_train, y_train = extract_all(train_ds, "Train")
    X_val, y_val = extract_all(val_ds, "Val")
    X_test, y_test = extract_all(test_ds, "Test")

    # Ultra Model
    model = UltraVSLModel(
        num_classes=num_classes,
        feature_dim=2048,
        hidden_dim=256,
        embedding_dim=256,
        k_subcenters=2,
        s=32.0,
        m_arc=0.25,
        m_cos=0.15
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=2, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = None
    best_epoch = 0

    print(f"\nTraining for {args.epochs} epochs with Feature CutMix & Multi-Scale Attention...")
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()

        # Feature CutMix & Jitter
        noise = torch.randn_like(X_train) * 0.025
        perm = torch.randperm(X_train.size(0))
        # 50% chance feature mixup
        if np.random.rand() > 0.5:
            lam = np.random.beta(0.2, 0.2)
            inputs = lam * (X_train + noise) + (1 - lam) * X_train[perm]
            logits, _ = model(inputs, y_train)
            loss = lam * criterion(logits, y_train) + (1 - lam) * criterion(logits, y_train[perm])
        else:
            inputs = X_train + noise
            logits, _ = model(inputs, y_train)
            loss = criterion(logits, y_train)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        optimizer.step()
        scheduler.step()

        # Val evaluation
        model.eval()
        with torch.no_grad():
            v_logits, _ = model(X_val, labels=None)
            v_acc = (v_logits.argmax(dim=1) == y_val).float().mean().item()

            if v_acc > best_val_acc or ep == 1:
                best_val_acc = v_acc
                best_epoch = ep
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep % 10 == 0 or ep == args.epochs:
            print(f"Epoch [{ep:02d}/{args.epochs}] Loss: {loss.item():.4f} | Val Top-1: {v_acc*100:.1f}% (Best: {best_val_acc*100:.1f}% @ Ep {best_epoch})")

    print(f"Done in {time.time()-t0:.2f}s! Best Val Top-1: {best_val_acc*100:.1f}%")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Save
    save_path = out_dir / "vsl_ultra_subcenter_best.pt"
    torch.save({
        "epoch": best_epoch,
        "model_state_dict": {k: v.half() for k, v in model.state_dict().items()},
        "num_classes": num_classes,
        "val_acc": best_val_acc,
        "class_to_idx": class_to_idx
    }, save_path)
    print(f"Saved best model to: {save_path}")

    # Final Evaluation on Test Set (100 classes)
    model.eval()
    with torch.no_grad():
        test_logits, test_embs = model(X_test, labels=None)
        probs = F.softmax(test_logits, dim=1)
        _, topk = probs.topk(5, dim=1)

        y_true = y_test.cpu().numpy()
        y_pred = topk[:, 0].cpu().numpy()

        top1 = (y_pred == y_true).mean()
        top3 = np.mean([y in topk[i, :3].cpu().numpy() for i, y in enumerate(y_true)])
        top5 = np.mean([y in topk[i, :5].cpu().numpy() for i, y in enumerate(y_true)])

        # Video-to-Video Multi-Centroid Gallery Search
        train_embs = model.forward_embedding(X_train)
        sim_matrix = torch.mm(test_embs, train_embs.t()).cpu().numpy()

        ret_top1_cnt, ret_top3_cnt, ret_top5_cnt = 0, 0, 0
        for i, yt in enumerate(y_true):
            sims = sim_matrix[i]
            nearest = np.argsort(sims)[::-1]
            classes = [int(y_train[k].item()) for k in nearest]
            seen, unique_c = set(), []
            for c in classes:
                if c not in seen:
                    seen.add(c)
                    unique_c.append(c)
                if len(unique_c) >= 5:
                    break

            if unique_c[0] == yt:
                ret_top1_cnt += 1
            if yt in unique_c[:3]:
                ret_top3_cnt += 1
            if yt in unique_c[:5]:
                ret_top5_cnt += 1

        ret_top1 = ret_top1_cnt / len(y_true)
        ret_top3 = ret_top3_cnt / len(y_true)
        ret_top5 = ret_top5_cnt / len(y_true)

    print("\n==================================================================")
    print("ULTRA MODEL FINAL BENCHMARK (100 CLASSES - 100 TEST CLIPS)")
    print("==================================================================")
    print(f"Sub-Center ArcCosFace Classification:")
    print(f"  Top-1 Accuracy: {top1*100:.2f}% ({int(top1*100)}/100)")
    print(f"  Top-3 Accuracy: {top3*100:.2f}%")
    print(f"  Top-5 Accuracy: {top5*100:.2f}%")
    print(f"\nSiamese Multi-Centroid Gallery Retrieval:")
    print(f"  Top-1 Accuracy: {ret_top1*100:.2f}% ({ret_top1_cnt}/100)")
    print(f"  Top-3 Accuracy: {ret_top3*100:.2f}%")
    print(f"  Top-5 Accuracy: {ret_top5*100:.2f}%")

    report = {
        "num_classes": num_classes,
        "subcenter_arccos": {"top1": round(top1, 4), "top3": round(top3, 4), "top5": round(top5, 4)},
        "siamese_gallery": {"top1": round(ret_top1, 4), "top3": round(ret_top3, 4), "top5": round(ret_top5, 4)}
    }
    with open(out_dir / "ultra_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
