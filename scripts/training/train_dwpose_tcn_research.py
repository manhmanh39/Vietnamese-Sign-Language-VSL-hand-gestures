#!/usr/bin/env python3
"""Hand+body DWPose Temporal CNN on signer-disjoint Multi-VSL skeleton clips."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/processed/skeleton_islr_manifest.csv"
OUT_DIR = ROOT / "research_checkpoints/dwpose_tcn"
REPORT_DIR = ROOT / "research_reports/dwpose_tcn"


class DWPoseDataset(Dataset):
    def __init__(self, frame, seq_len=32, augment=False):
        self.frame = frame.reset_index(drop=True)
        self.seq_len = seq_len
        self.augment = augment

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        data = np.load(ROOT / row["skeleton_path"])
        xy = data["all_xy"].astype(np.float32)
        score = data["all_score"].astype(np.float32)
        body = np.arange(17)
        hands = np.arange(91, 128)
        selected = np.concatenate([body, hands])
        xy = xy[:, selected, :]
        score = score[:, selected]

        if len(xy) >= self.seq_len:
            if self.augment:
                start = np.random.randint(0, len(xy) - self.seq_len + 1)
            else:
                start = 0
            xy = xy[start:start + self.seq_len]
            score = score[start:start + self.seq_len]
        else:
            pad_xy = np.zeros((self.seq_len - len(xy), 54, 2), dtype=np.float32)
            pad_score = np.zeros((self.seq_len - len(xy), 54), dtype=np.float32)
            xy = np.concatenate([xy, pad_xy], axis=0)
            score = np.concatenate([score, pad_score], axis=0)

        valid = score > 0.1
        xy = np.where(valid[:, :, None], xy, 0.0)
        if xy.shape[0]:
            left_shoulder = xy[:, 5:6, :] if 5 < 17 else xy[:, :1, :]
            right_shoulder = xy[:, 6:7, :] if 6 < 17 else xy[:, :1, :]
            shoulder_center = (left_shoulder + right_shoulder) / 2.0
            shoulder_width = np.linalg.norm(left_shoulder - right_shoulder, axis=-1, keepdims=True)
            shoulder_width = np.maximum(shoulder_width, 20.0)
            xy[:, :17, :] = (xy[:, :17, :] - shoulder_center) / shoulder_width

        velocity = np.zeros_like(xy)
        velocity[1:] = xy[1:] - xy[:-1]
        features = np.concatenate([xy, score[:, :, None], velocity], axis=-1)
        if self.augment:
            features[:, :17, :2] += np.random.normal(0, 0.01, features[:, :17, :2].shape).astype(np.float32)
        return torch.from_numpy(features), int(row["class_id"]), str(row["signer_id"])


class TemporalBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        x = F.gelu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return F.gelu(x + residual)


class DWPoseTCN(nn.Module):
    def __init__(self, num_classes=100, hidden_dim=256):
        super().__init__()
        self.frame_projection = nn.Sequential(
            nn.Linear(54 * 5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.blocks = nn.Sequential(*[TemporalBlock(hidden_dim, d) for d in (1, 2, 4, 8)])
        self.attention = nn.Linear(hidden_dim, 1)
        self.class_weights = nn.Parameter(torch.randn(num_classes, hidden_dim) * 0.02)

    def forward(self, x):
        valid = x[:, :, :, 3].amax(dim=2) > 0.1
        empty = ~valid.any(dim=1)
        if empty.any():
            valid[empty, 0] = True
        tokens = self.frame_projection(x.reshape(x.shape[0], x.shape[1], -1))
        tokens = self.blocks(tokens.transpose(1, 2)).transpose(1, 2)
        scores = self.attention(tokens).squeeze(-1).masked_fill(~valid, -1e4)
        pooled = (tokens * scores.softmax(dim=1).unsqueeze(-1)).sum(dim=1)
        pooled = F.normalize(pooled, dim=-1)
        weights = F.normalize(self.class_weights, dim=-1)
        return 16.0 * pooled @ weights.t()


def metrics(probabilities, labels):
    predictions = probabilities.argmax(dim=1)
    top = probabilities.topk(5, dim=1).indices
    labels_np = labels.numpy()
    pred_np = predictions.numpy()
    _, _, macro_f1, _ = precision_recall_fscore_support(labels_np, pred_np, average="macro", zero_division=0)
    return {
        "top1": round(float((predictions == labels).float().mean()), 6),
        "top3": round(float((top[:, :3] == labels[:, None]).any(dim=1).float().mean()), 6),
        "top5": round(float((top == labels[:, None]).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def evaluate(model, loader, device):
    model.eval()
    logits_parts = []
    labels_parts = []
    signers = []
    started = time.perf_counter()
    with torch.inference_mode():
        for features, labels, batch_signers in loader:
            logits_parts.append(model(features.to(device)).float().cpu())
            labels_parts.append(labels)
            signers.extend(batch_signers)
    logits = torch.cat(logits_parts)
    labels = torch.cat(labels_parts)
    elapsed_ms = 1000.0 * (time.perf_counter() - started) / len(labels)
    return logits, labels, signers, metrics(logits.softmax(dim=1), labels), elapsed_ms


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(MANIFEST)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    train_loader = DataLoader(DWPoseDataset(train_df, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(DWPoseDataset(val_df), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = DWPoseTCN(num_classes=100).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = OUT_DIR / f"dwpose_tcn_seed{args.seed}_best.pt"

    best_score = -1.0
    stale = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for features, labels, _ in train_loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            sample_count += len(labels)
        scheduler.step()

        _, _, _, val_metrics, val_latency = evaluate(model, val_loader, device)
        score = 0.5 * val_metrics["top1"] + 0.5 * val_metrics["macro_f1"]
        history.append({"epoch": epoch, "train_loss": loss_sum / sample_count, "validation": val_metrics, "validation_score": round(score, 6), "latency_ms_per_sample": round(val_latency, 3)})
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
        if score > best_score:
            best_score = score
            stale = 0
            torch.save({"architecture": "DWPose 54-joint hand+body Temporal CNN", "seed": args.seed, "epoch": epoch, "model_state_dict": model.state_dict(), "val_metrics": val_metrics, "validation_score": score, "num_classes": 100, "num_joints": 54, "channels": 5}, best_path)
        else:
            stale += 1
        if stale >= args.patience:
            break

    test_metrics = None
    test_latency = None
    test_per_signer = None
    test_per_class = None
    if args.test:
        test_loader = DataLoader(DWPoseDataset(test_df), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_logits, test_labels, test_signers, test_metrics, test_latency = evaluate(model, test_loader, device)
        predictions = test_logits.argmax(dim=1).numpy()
        labels_np = test_labels.numpy()
        precision, recall, f1, support = precision_recall_fscore_support(labels_np, predictions, labels=np.arange(100), zero_division=0)
        test_per_class = {str(i): {"precision": round(float(precision[i]), 6), "recall": round(float(recall[i]), 6), "f1": round(float(f1[i]), 6), "support": int(support[i])} for i in range(100)}
        signer_frame = pd.DataFrame({"signer_id": test_signers, "correct": (predictions == labels_np).astype(float)})
        test_per_signer = signer_frame.groupby("signer_id")["correct"].agg(["count", "mean"]).reset_index().rename(columns={"mean": "accuracy"}).to_dict("records")

    best = torch.load(best_path, map_location="cpu", weights_only=False)
    result = {
        "architecture": "DWPose 54-joint hand+body Temporal CNN",
        "seed": args.seed,
        "data": {"dataset": "Multi-VSL-front-skeleton", "train": len(train_df), "validation": len(val_df), "test": len(test_df), "classes": 100, "signers_train": train_df["signer_id"].nunique(), "signers_validation": val_df["signer_id"].nunique(), "signers_test": test_df["signer_id"].nunique()},
        "training": {"epochs_completed": len(history), "batch_size": args.batch_size, "lr": 1e-3, "weight_decay": 1e-3, "train_seconds": round(time.perf_counter() - started, 2), "test_was_used_for_selection": False, "test_evaluated": args.test},
        "validation": best["val_metrics"],
        "validation_score": best["validation_score"],
        "test": test_metrics,
        "test_latency_ms_per_sample": test_latency,
        "test_per_signer": test_per_signer,
        "test_per_class": test_per_class,
        "checkpoint": str(best_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256(best_path),
        "history": history,
    }
    report_path = REPORT_DIR / f"dwpose_tcn_seed{args.seed}.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("history", "test_per_class")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
