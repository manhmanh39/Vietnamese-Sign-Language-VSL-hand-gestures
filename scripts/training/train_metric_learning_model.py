"""
scripts/training/train_metric_learning_model.py
Deep Metric Learning (CosFace / Large-Margin Cosine Loss + Siamese Retrieval) for VSL.
Key Highlights:
1. Spatial-Temporal Video Encoder: Pretrained ResNet-50 + BiGRU + Temporal Attention.
2. CosFace (Large-Margin Cosine Embedding): Maps video gestures into a normalized hypersphere.
   Minimizes intra-class cosine distance and maximizes inter-class angular margin.
3. Few-shot k-NN / Cosine Similarity Retrieval:
   Enables zero-shot/few-shot sign recognition across larger vocabulary without retraining head.
4. Scale-up: Evaluated on Top-100 VSL classes (expanded from 28 pilot classes).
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
from torch.utils.data import Dataset, DataLoader

from scripts.training.train_sign_recognition_model import (
    sample_video_frames,
    CachedVSLDataset,
    TemporalAttention,
    pre_extract_embeddings
)


# ==============================================================================
# COSFACE / LARGE-MARGIN COSINE HEAD
# ==============================================================================

class CosFaceHead(nn.Module):
    """Large Margin Cosine Loss (CosFace) Head for metric learning."""

    def __init__(self, in_features: int, num_classes: int, s: float = 30.0, m: float = 0.35):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.s = s  # scale parameter
        self.m = m  # cosine margin
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, input_features: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Normalize features & weights to unit hypersphere
        norm_features = F.normalize(input_features, p=2, dim=1)
        norm_weights = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(norm_features, norm_weights)  # [B, num_classes]

        if labels is None:
            return cosine * self.s

        # Apply additive cosine margin (cos(theta) - m) to ground truth class
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        output = self.s * (cosine - one_hot * self.m)
        return output


class MetricVSLClassifier(nn.Module):
    """End-to-End Metric Learning VSL Encoder with CosFace Head."""

    def __init__(
        self,
        num_classes: int,
        feature_dim: int = 2048,
        hidden_dim: int = 256,
        embedding_dim: int = 256,
        dropout: float = 0.35,
        s: float = 30.0,
        m: float = 0.35
    ):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim

        # Temporal BiGRU
        self.temporal_gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0
        )

        # Temporal Attention
        self.attention = TemporalAttention(hidden_dim * 2)

        # Metric Projection Layer
        self.projector = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim)
        )

        # CosFace Loss Head
        self.cosface = CosFaceHead(embedding_dim, num_classes, s=s, m=m)

    def forward_embedding(self, emb_seq: torch.Tensor) -> torch.Tensor:
        gru_out, _ = self.temporal_gru(emb_seq)
        context = self.attention(gru_out)
        embedding = self.projector(context)
        return F.normalize(embedding, p=2, dim=1)

    def forward(self, emb_seq: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        norm_emb = self.forward_embedding(emb_seq)
        logits = self.cosface(norm_emb, labels)
        return logits, norm_emb


# ==============================================================================
# MAIN TRAINING & EVALUATION PIPELINE
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train Metric Learning (CosFace) VSL Model.")
    parser.add_argument("--data-dir", type=str, default="VSL_Dataset/training_data_top100")
    parser.add_argument("--output-dir", type=str, default="VSL_Dataset/checkpoints_metric")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--s", type=float, default=30.0)
    parser.add_argument("--m", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "class_to_idx.json", "r", encoding="utf-8") as f:
        class_to_idx = json.load(f)

    num_classes = len(class_to_idx)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"==================================================================")
    print(f"TRAINING METRIC LEARNING (COSFACE) VSL MODEL ({num_classes} CLASSES)")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Parameters: Scale={args.s}, Margin={args.m}, EmbeddingDim={args.embedding_dim}")
    print(f"==================================================================\n")

    # Load ResNet50 spatial extractor
    ckpt_path = Path("/home/embiekhochiu/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth")
    res50 = models.resnet50()
    res50.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    spatial_backbone = nn.Sequential(*list(res50.children())[:-1]).to(device).eval()

    # Datasets
    train_ds = CachedVSLDataset(data_dir / "train_manifest.csv", frame_size=224, is_train=False, preload=False)
    val_ds = CachedVSLDataset(data_dir / "val_manifest.csv", frame_size=224, is_train=False, preload=False)
    test_ds = CachedVSLDataset(data_dir / "test_manifest.csv", frame_size=224, is_train=False, preload=False)

    def extract_all(dataset, name="split"):
        print(f"Pre-extracting ResNet50 spatial features for {name} ({len(dataset)} clips)...")
        t0 = time.time()
        X_list, y_list = [], []
        with torch.no_grad():
            for i in range(len(dataset)):
                tensor, label, _ = dataset[i]
                tensor = tensor.to(device)
                feats = spatial_backbone(tensor).flatten(1)  # [16, 2048]
                X_list.append(feats.cpu())
                y_list.append(label)
        print(f"  Extracted {len(dataset)} clips in {time.time()-t0:.2f}s!")
        return torch.stack(X_list), torch.tensor(y_list, dtype=torch.long)

    X_train, y_train = extract_all(train_ds, "Train")
    X_val, y_val = extract_all(val_ds, "Val")
    X_test, y_test = extract_all(test_ds, "Test")

    X_train, y_train = X_train.to(device), y_train.to(device)
    X_val, y_val = X_val.to(device), y_val.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)

    # Initialize Metric Model
    model = MetricVSLClassifier(
        num_classes=num_classes,
        feature_dim=2048,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=0.35,
        s=args.s,
        m=args.m
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()

    best_val_top1 = 0.0
    best_state = None
    best_epoch = 0

    print(f"\nTraining CosFace Metric Embedding for {args.epochs} epochs...")
    t_train = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()

        # Multi-scale feature perturbation & temporal dropout
        noise = torch.randn_like(X_train) * 0.03
        mask = (torch.rand(X_train.shape[0], X_train.shape[1], 1, device=device) > 0.1).float()
        aug_train = (X_train + noise) * mask

        logits, _ = model(aug_train, y_train)
        loss = criterion(logits, y_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
        optimizer.step()
        scheduler.step()

        # Validation (Cosine Nearest Centroid / CosFace inference)
        model.eval()
        with torch.no_grad():
            v_logits, _ = model(X_val, labels=None)
            v_preds = v_logits.argmax(dim=1)
            v_top1 = (v_preds == y_val).float().mean().item()

            if v_top1 > best_val_top1 or ep == 1:
                best_val_top1 = v_top1
                best_epoch = ep
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep % 10 == 0 or ep == args.epochs:
            train_acc = (logits.argmax(dim=1) == y_train).float().mean().item()
            print(f"Epoch [{ep:02d}/{args.epochs}] Loss: {loss.item():.4f} | Train Acc: {train_acc*100:.1f}% | "
                  f"Val Top-1: {v_top1*100:.1f}% (Best: {best_val_top1*100:.1f}% @ Ep {best_epoch})")

    print(f"\nTraining completed in {time.time()-t_train:.2f}s! Best Val Top-1: {best_val_top1*100:.1f}% at Epoch {best_epoch}")

    # Save Best Metric Model
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    save_ckpt = {
        "epoch": best_epoch,
        "model_state_dict": {k: v.half() for k, v in model.state_dict().items()},
        "num_classes": num_classes,
        "embedding_dim": args.embedding_dim,
        "hidden_dim": args.hidden_dim,
        "s": args.s,
        "m": args.m,
        "class_to_idx": class_to_idx,
        "val_top1": best_val_top1
    }
    torch.save(save_ckpt, out_dir / "vsl_metric_cosface_best.pt")
    print(f"Model saved to: {out_dir / 'vsl_metric_cosface_best.pt'}")

    # ==============================================================================
    # DUAL EVALUATION ON TEST SET (100 CLASSES)
    # 1. CosFace Direct Hypersphere Centroid Matching
    # 2. k-NN Siamese Video-to-Video Metric Retrieval
    # ==============================================================================
    print(f"\n==================================================================")
    print(f"EVALUATING METRIC MODEL ON TEST SET ({len(X_test)} CLIPS - {num_classes} CLASSES)")
    print(f"==================================================================")

    model.eval()
    with torch.no_grad():
        # 1. CosFace Logits Evaluation
        test_logits, test_embs = model(X_test, labels=None)
        probs = F.softmax(test_logits, dim=1)
        _, topk = probs.topk(5, dim=1)

        y_true = y_test.cpu().numpy()
        y_pred = topk[:, 0].cpu().numpy()

        top1 = (y_pred == y_true).mean()
        top3 = np.mean([y in topk[i, :3].cpu().numpy() for i, y in enumerate(y_true)])
        top5 = np.mean([y in topk[i, :5].cpu().numpy() for i, y in enumerate(y_true)])

        # 2. Siamese Metric Retrieval (Comparing Test Video Embedding with Train Video Embeddings)
        train_embs = model.forward_embedding(X_train)  # [519, embedding_dim]
        # Pairwise Cosine Similarity matrix: [100, 519]
        sim_matrix = torch.mm(test_embs, train_embs.t()).cpu().numpy()

        retrieval_top1_correct = 0
        retrieval_top3_correct = 0
        retrieval_top5_correct = 0

        for i, yt in enumerate(y_true):
            sim_scores = sim_matrix[i]
            nearest_train_indices = np.argsort(sim_scores)[::-1]
            nearest_classes = [int(y_train[idx].item()) for idx in nearest_train_indices]

            # Unique top nearest classes
            seen = set()
            unique_nearest = []
            for c in nearest_classes:
                if c not in seen:
                    seen.add(c)
                    unique_nearest.append(c)
                if len(unique_nearest) >= 5:
                    break

            if unique_nearest[0] == yt:
                retrieval_top1_correct += 1
            if yt in unique_nearest[:3]:
                retrieval_top3_correct += 1
            if yt in unique_nearest[:5]:
                retrieval_top5_correct += 1

        ret_top1 = retrieval_top1_correct / len(y_true)
        ret_top3 = retrieval_top3_correct / len(y_true)
        ret_top5 = retrieval_top5_correct / len(y_true)

    print(f"\n[METHOD A: CosFace Hypersphere Centroid Matching]")
    print(f"  Top-1 Accuracy: {top1*100:.2f}% ({int(top1*len(y_true))}/{len(y_true)})")
    print(f"  Top-3 Accuracy: {top3*100:.2f}%")
    print(f"  Top-5 Accuracy: {top5*100:.2f}%")

    print(f"\n[METHOD B: Siamese Pairwise Video-to-Video Retrieval]")
    print(f"  Top-1 Accuracy: {ret_top1*100:.2f}% ({retrieval_top1_correct}/{len(y_true)})")
    print(f"  Top-3 Accuracy: {ret_top3*100:.2f}%")
    print(f"  Top-5 Accuracy: {ret_top5*100:.2f}%")

    # Save metric report
    report = {
        "num_classes": num_classes,
        "test_clips": len(y_true),
        "cosface_centroid": {
            "top1": round(top1, 4),
            "top3": round(top3, 4),
            "top5": round(top5, 4)
        },
        "siamese_pairwise_retrieval": {
            "top1": round(ret_top1, 4),
            "top3": round(ret_top3, 4),
            "top5": round(ret_top5, 4)
        }
    }
    with open(out_dir / "metric_learning_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport written to: {out_dir / 'metric_learning_benchmark.json'}")


if __name__ == "__main__":
    main()
