#!/usr/bin/env python3
"""VSL‑TransFusion training script

- Backbone: ViT‑B/16 (timm) applied per video frame
- Temporal aggregation: simple attention (learnable weights) over frame features
- Gloss encoder: hash‑based embedding (lightweight, no external download)
- Metric head: CosFace (large‑margin cosine loss) for 100 classes

Usage example:
    python3 -m scripts.training.train_transfusion \
        --epochs 5 --batch-size 4 \
        --result-path VSL_Dataset/checkpoints_metric/transfusion_result.json \
        --checkpoint-path VSL_Dataset/checkpoints_metric/transfusion_best.pt
"""

import argparse, json, os, random, time
from pathlib import Path

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import timm
import cv2
import pandas as pd

# ---------------------------------------------------------------------------
# Utility: sample video frames (same as in other scripts)
def sample_video_frames(path: str, num_frames: int = 16, frame_size: int = 224, is_train: bool = False):
    """Uniformly sample `num_frames` frames from a video, centre‑crop and resize.
    Returns a numpy array of shape (T, H, W, C)."""
    p = Path(path)
    if not p.is_file():
        return np.zeros((num_frames, frame_size, frame_size, 3), dtype=np.uint8)
    cap = cv2.VideoCapture(str(p))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0 or not cap.isOpened():
        cap.release()
        return np.zeros((num_frames, frame_size, frame_size, 3), dtype=np.uint8)
    # uniform indices
    indices = np.linspace(0, max(total - 1, 0), num_frames, dtype=int)
    frames = []
    cur = 0
    idx_ptr = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if cur == indices[idx_ptr]:
            h, w = frame.shape[:2]
            crop = min(h, w)
            top = (h - crop) // 2
            left = (w - crop) // 2
            cropped = frame[top:top + crop, left:left + crop]
            resized = cv2.resize(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB), (frame_size, frame_size))
            frames.append(resized)
            idx_ptr += 1
            if idx_ptr >= len(indices):
                break
        cur += 1
    cap.release()
    # pad if needed
    while len(frames) < num_frames:
        frames.append(frames[-1].copy() if frames else np.zeros((frame_size, frame_size, 3), dtype=np.uint8))
    return np.stack(frames[:num_frames])

# ---------------------------------------------------------------------------
# Dataset wrapper – extracts video_path, label_idx, and gloss text
class VSLTransfusionDataset(Dataset):
    def __init__(self, manifest_path: Path, is_train: bool = True):
        self.df = pd.read_csv(manifest_path)
        self.is_train = is_train
        # Ensure required columns exist
        if 'label_idx' not in self.df.columns:
            raise RuntimeError('manifest must contain column `label_idx`')
        if 'gloss' not in self.df.columns:
            # fall back to using `gloss_original` if present
            if 'gloss_original' in self.df.columns:
                self.df['gloss'] = self.df['gloss_original']
            else:
                self.df['gloss'] = ''
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        frames = sample_video_frames(row['video_path'], is_train=self.is_train)  # (T, H, W, C)
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0  # (T, C, H, W)
        label = int(row['label_idx'])
        gloss = str(row['gloss'])
        return frames, label, gloss

# ---------------------------------------------------------------------------
# Simple hash‑based Gloss Encoder (lightweight, no external download)
class GlossHashEncoder(nn.Module):
    def __init__(self, embed_dim: int = 256, vocab_size: int = 10000):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.vocab_size = vocab_size
    def forward(self, gloss_list):
        # Very simple hash: Python's built‑in hash modulo vocab_size
        indices = []
        for txt in gloss_list:
            h = hash(txt) % self.vocab_size
            indices.append(h)
        idx_tensor = torch.tensor(indices, dtype=torch.long, device=self.emb.weight.device)
        return self.emb(idx_tensor)  # (B, embed_dim)

# ---------------------------------------------------------------------------
# Temporal Attention – learnable weighting over frame embeddings
class TemporalAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Linear(dim, 1)
    def forward(self, x):  # x: (B, T, D)
        scores = self.attn(x).squeeze(-1)          # (B, T)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (B, T, 1)
        agg = (x * weights).sum(dim=1)            # (B, D)
        return agg

# ---------------------------------------------------------------------------
# Full VSL‑TransFusion model
class VSLTransFusion(nn.Module):
    def __init__(self, backbone_name='vit_base_patch16_224', gloss_embed_dim=256, num_classes=100):
        super().__init__()
        # ViT backbone – output embed dim
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
        self.backbone.head = nn.Identity()
        self.backbone.eval()  # we keep frozen for demo – can be unfrozen later
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone_dim = self.backbone.embed_dim if hasattr(self.backbone, 'embed_dim') else self.backbone.head.in_features
        # Temporal aggregation
        self.temporal_att = TemporalAttention(self.backbone_dim)
        # Gloss encoder
        self.gloss_enc = GlossHashEncoder(embed_dim=gloss_embed_dim)
        # Fusion & metric head
        self.fusion_dim = self.backbone_dim + gloss_embed_dim
        self.cosface = CosFaceHead(in_features=self.fusion_dim, num_classes=num_classes)
    def forward(self, video, gloss_list, labels=None):
        B, T, C, H, W = video.shape
        # reshape to (B*T, C, H, W) and feed through ViT
        video_flat = video.view(B * T, C, H, W).to(next(self.parameters()).device)
        with torch.no_grad():
            feats = self.backbone(video_flat)        # (B*T, D)
        feats = feats.view(B, T, -1)                # (B, T, D)
        vid_feat = self.temporal_att(feats)        # (B, D)
        gloss_feat = self.gloss_enc(gloss_list)    # (B, G)
        fused = torch.cat([vid_feat, gloss_feat], dim=1)  # (B, D+G)
        logits, norm_emb = self.cosface(fused, labels)
        return logits, norm_emb

# ---------------------------------------------------------------------------
# CosFace head – same as in original repo
class CosFaceHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, s: float = 30.0, m: float = 0.35):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.randn(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
    def forward(self, x, labels=None):
        # normalize
        x_norm = F.normalize(x, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(x_norm, w_norm)  # (B, C)
        if labels is None:
            return cosine * self.s, x_norm
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        logits = self.s * (cosine - one_hot * self.m)
        return logits, x_norm

# ---------------------------------------------------------------------------
def train_one(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    data_dir = Path(args.data_dir)
    train_set = VSLTransfusionDataset(data_dir / 'train_manifest.csv', is_train=True)
    val_set   = VSLTransfusionDataset(data_dir / 'val_manifest.csv',   is_train=False)
    test_set  = VSLTransfusionDataset(data_dir / 'test_manifest.csv',  is_train=False)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_set,  batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = VSLTransFusion(backbone_name=args.backbone, gloss_embed_dim=args.gloss_dim, num_classes=args.num_classes)
    model.to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for frames, labels, gloss in train_loader:
            frames = frames.to(device)          # (B, T, C, H, W)
            labels = labels.to(device)
            logits, _ = model(frames, gloss, labels)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # validation
        model.eval()
        total = 0
        correct1 = correct3 = correct5 = 0
        with torch.no_grad():
            for frames, labels, gloss in val_loader:
                frames = frames.to(device)
                logits, _ = model(frames, gloss)
                probs = F.softmax(logits, dim=1)
                topk = probs.topk(5, dim=1).indices
                total += labels.size(0)
                correct1 += (topk[:, 0] == labels.to(device)).sum().item()
                correct3 += (topk[:, :3] == labels.unsqueeze(1).to(device)).any(dim=1).sum().item()
                correct5 += (topk[:, :5] == labels.unsqueeze(1).to(device)).any(dim=1).sum().item()
        val_top1 = correct1 / total
        print(f'Epoch {epoch}/{args.epochs} – Val Top1 {val_top1:.3f}')
        if val_top1 > best_val:
            best_val = val_top1
            torch.save({
                'backbone': args.backbone,
                'state_dict': model.state_dict()
            }, args.checkpoint_path)
    # Final test evaluation
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    total = correct1 = correct3 = correct5 = 0
    with torch.no_grad():
        for frames, labels, gloss in test_loader:
            frames = frames.to(device)
            logits, _ = model(frames, gloss)
            probs = F.softmax(logits, dim=1)
            topk = probs.topk(5, dim=1).indices
            total += labels.size(0)
            correct1 += (topk[:, 0] == labels.to(device)).sum().item()
            correct3 += (topk[:, :3] == labels.unsqueeze(1).to(device)).any(dim=1).sum().item()
            correct5 += (topk[:, :5] == labels.unsqueeze(1).to(device)).any(dim=1).sum().item()
    test_res = {
        "top1": correct1 / total,
        "top3": correct3 / total,
        "top5": correct5 / total
    }
    out = {
        "model": args.backbone,
        "val_top1": best_val,
        "test": test_res
    }
    with open(args.result_path, 'w') as f:
        json.dump(out, f, indent=2)
    print('Training finished – results saved to', args.result_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='VSL‑TransFusion training')
    parser.add_argument('--data-dir', type=str, default='VSL_Dataset/training_data_top100')
    parser.add_argument('--backbone', type=str, default='vit_base_patch16_224')
    parser.add_argument('--gloss-dim', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num-classes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--checkpoint-path', type=str, default='VSL_Dataset/checkpoints_metric/transfusion_best.pt')
    parser.add_argument('--result-path', type=str, default='VSL_Dataset/checkpoints_metric/transfusion_result.json')
    args = parser.parse_args()
    train_one(args)
