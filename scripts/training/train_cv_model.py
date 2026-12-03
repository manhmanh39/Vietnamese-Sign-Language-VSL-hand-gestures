#!/usr/bin/env python3
"""Training script for various CV backbones (ResNet, ViT, EfficientNet)

Usage:
  python3 -m scripts.training.train_cv_model --model resnet50   # default backbone
  python3 -m scripts.training.train_cv_model --model vit_b16    # Vision Transformer (timm)
  python3 -m scripts.training.train_cv_model --model efficientnet_b3

The script uses the VSL video dataset (train/val/test manifests) and the
`sample_video_frames` utility from `scripts/training/train_sign_recognition_model.py` to sample
16 frames per video, resize to 224×224, and apply minimal augmentation.
Each frame is passed through the chosen backbone, the frame‑wise features are
averaged, and a linear classifier is trained with Cross‑Entropy loss.
Results (top‑1 / top‑3 / top‑5) are saved to `VSL_Dataset/checkpoints_metric`
as JSON.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import timm

# Re‑use the frame sampler from the sign‑recognition script
def sample_video_frames(path: str, num_frames: int = 16, frame_size: int = 224, is_train: bool = False):
    import cv2
    p = Path(path)
    if not p.exists():
        return np.zeros((num_frames, frame_size, frame_size, 3), dtype=np.uint8)
    cap = cv2.VideoCapture(str(p))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0 or not cap.isOpened():
        cap.release()
        return np.zeros((num_frames, frame_size, frame_size, 3), dtype=np.uint8)
    # simple uniform sampling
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
            cropped = frame[top:top+crop, left:left+crop]
            resized = cv2.resize(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB), (frame_size, frame_size))
            frames.append(resized)
            idx_ptr += 1
            if idx_ptr >= len(indices):
                break
        cur += 1
    cap.release()
    while len(frames) < num_frames:
        frames.append(frames[-1].copy() if frames else np.zeros((frame_size, frame_size, 3), dtype=np.uint8))
    return np.stack(frames[:num_frames])

class VideoDataset(Dataset):
    def __init__(self, manifest_path: Path, is_train: bool = True, preload: bool = False):
        import pandas as pd
        self.df = pd.read_csv(manifest_path)
        self.is_train = is_train
        self.preload = preload
        if preload:
            self.cache = []
            for _, row in self.df.iterrows():
                frames = sample_video_frames(row['video_path'], is_train=is_train)
                self.cache.append((frames, int(row['label'])))
        else:
            self.cache = None
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        if self.preload:
            frames, label = self.cache[idx]
        else:
            row = self.df.iloc[idx]
            frames = sample_video_frames(row['video_path'], is_train=self.is_train)
            label = int(row.get('label_idx', row.get('label', -1)))
        # (T, H, W, C) -> (T, C, H, W)
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        return frames, label

def get_backbone(name: str, device: torch.device):
    if name.startswith('resnet'):
        backbone = getattr(models, name)(pretrained=True)
        backbone.fc = nn.Identity()
    else:
        backbone = timm.create_model(name, pretrained=True, num_classes=0)
    backbone.to(device)
    backbone.eval()
    return backbone

def train_one_model(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    train_set = VideoDataset(data_dir / 'train_manifest.csv', is_train=True)
    val_set = VideoDataset(data_dir / 'val_manifest.csv', is_train=False)
    test_set = VideoDataset(data_dir / 'test_manifest.csv', is_train=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=2)

    backbone = get_backbone(args.backbone, device)
    # classifier on top of averaged frame features
    classifier = nn.Linear(backbone.fc.in_features if hasattr(backbone, 'fc') else backbone.num_features, args.num_classes)
    classifier.to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=args.lr)

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        classifier.train()
        for frames, labels in train_loader:
            B, T, C, H, W = frames.shape
            frames = frames.view(B * T, C, H, W).to(device)
            with torch.no_grad():
                feats = backbone(frames)  # (B*T, D)
            feats = feats.view(B, T, -1).mean(1)  # average over time -> (B, D)
            logits = classifier(feats)
            loss = F.cross_entropy(logits, labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # validation
        classifier.eval()
        correct1 = correct3 = correct5 = total = 0
        with torch.no_grad():
            for frames, labels in val_loader:
                B, T, C, H, W = frames.shape
                frames = frames.view(B * T, C, H, W).to(device)
                feats = backbone(frames)
                feats = feats.view(B, T, -1).mean(1)
                logits = classifier(feats)
                probs = F.softmax(logits, dim=1)
                topk = probs.topk(5, dim=1).indices
                total += B
                correct1 += (topk[:, 0] == labels.to(device)).sum().item()
                correct3 += (topk[:, :3] == labels.to(device).unsqueeze(1)).any(dim=1).sum().item()
                correct5 += (topk[:, :5] == labels.to(device).unsqueeze(1)).any(dim=1).sum().item()
        acc1, acc3, acc5 = correct1/total, correct3/total, correct5/total
        print(f'Epoch {epoch}/{args.epochs} – Val Top1 {acc1:.3f} Top3 {acc3:.3f} Top5 {acc5:.3f}')
        if acc1 > best_val:
            best_val = acc1
            torch.save({'backbone': args.backbone, 'state_dict': classifier.state_dict()}, args.checkpoint_path)
    # final test evaluation
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    classifier.load_state_dict(checkpoint['state_dict'])
    classifier.eval()
    correct1 = correct3 = correct5 = total = 0
    with torch.no_grad():
        for frames, labels in test_loader:
            B, T, C, H, W = frames.shape
            frames = frames.view(B * T, C, H, W).to(device)
            feats = backbone(frames)
            feats = feats.view(B, T, -1).mean(1)
            logits = classifier(feats)
            probs = F.softmax(logits, dim=1)
            topk = probs.topk(5, dim=1).indices
            total += B
            correct1 += (topk[:, 0] == labels.to(device)).sum().item()
            correct3 += (topk[:, :3] == labels.to(device).unsqueeze(1)).any(dim=1).sum().item()
            correct5 += (topk[:, :5] == labels.to(device).unsqueeze(1)).any(dim=1).sum().item()
    test_res = {"top1": correct1/total, "top3": correct3/total, "top5": correct5/total}
    # write per‑model result
    out = {
        "model": args.backbone,
        "val_top1": best_val,
        "test": test_res
    }
    with open(args.result_path, 'w') as f:
        json.dump(out, f, indent=2)
    print('Finished', out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CV backbone training on VSL video dataset')
    parser.add_argument('--data-dir', type=str, default='VSL_Dataset/training_data_top100')
    parser.add_argument('--backbone', type=str, default='resnet50', help='resnet50 | vit_b16 | efficientnet_b3')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num-classes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--checkpoint-path', type=str, default='VSL_Dataset/checkpoints_metric/best_ckpt.pt')
    parser.add_argument('--result-path', type=str, default='VSL_Dataset/checkpoints_metric/result.json')
    args = parser.parse_args()
    train_one_model(args)
