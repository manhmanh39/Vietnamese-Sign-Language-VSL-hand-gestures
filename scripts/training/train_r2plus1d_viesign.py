#!/usr/bin/env python3
"""Fine-tune a pretrained R(2+1)D-18 video classifier on VieSign-10K."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import Dataset, DataLoader
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/processed/islr_manifest.csv"
OUT_DIR = ROOT / "research_checkpoints/r2plus1d"
REPORT_DIR = ROOT / "research_reports/r2plus1d"

MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)


class VieSignVideoDataset(Dataset):
    def __init__(self, frame, split, num_frames=16, frame_size=112, augment=False):
        self.frame = frame
        self.df = frame.reset_index(drop=True)
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        path = ROOT / str(row["video_path"])
        cap = cv2.VideoCapture(str(path))
        frames = []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        cap.release()

        if not frames:
            video = np.zeros((self.num_frames, self.frame_size, self.frame_size, 3), dtype=np.uint8)
        else:
            count = len(frames)
            if self.augment:
                span = max(1, count - self.num_frames)
                start = int(np.random.randint(0, span + 1))
            else:
                start = 0
            if count <= self.num_frames:
                indices = np.linspace(0, count - 1, self.num_frames).astype(int)
            else:
                if self.augment:
                    indices = np.linspace(start, min(count - 1, start + self.num_frames - 1), self.num_frames).astype(int)
                else:
                    indices = np.linspace(0, count - 1, self.num_frames).astype(int)

            sampled = []
            for idx in indices:
                image = frames[min(idx, count - 1)]
                h, w = image.shape[:2]
                size = min(h, w)
                if self.augment:
                    scale = float(np.random.uniform(0.88, 1.0))
                    crop = int(size * scale)
                    top = int(np.random.randint(0, max(1, h - crop + 1)))
                    left = int(np.random.randint(0, max(1, w - crop + 1)))
                else:
                    crop = size
                    top = (h - crop) // 2
                    left = (w - crop) // 2
                crop_image = image[top:top + crop, left:left + crop]
                crop_image = cv2.resize(crop_image, (self.frame_size, self.frame_size), interpolation=cv2.INTER_LINEAR)
                if self.augment:
                    if np.random.rand() < 0.5:
                        crop_image = np.ascontiguousarray(crop_image[:, ::-1])
                    crop_image = np.clip(crop_image.astype(np.float32) * float(np.random.uniform(0.85, 1.15)) + float(np.random.uniform(-10, 10)), 0, 255).astype(np.uint8)
                sampled.append(crop_image)
            video = np.stack(sampled)

        tensor = torch.from_numpy(video).permute(3, 0, 1, 2).float().div(255.0)
        tensor = (tensor - MEAN) / STD
        return tensor, int(row["class_id"]), str(row["sample_id"]), str(row["signer_id"])


def metrics(logits, labels):
    probabilities = logits.softmax(dim=1)
    predictions = probabilities.argmax(dim=1)
    top = probabilities.topk(5, dim=1).indices
    label_array = labels.cpu().numpy()
    prediction_array = predictions.cpu().numpy()
    _, _, macro_f1, _ = precision_recall_fscore_support(label_array, prediction_array, average="macro", zero_division=0)
    return {
        "top1": round(float((predictions.cpu() == labels.cpu()).float().mean()), 6),
        "top3": round(float((top[:, :3].cpu() == labels[:, None].cpu()).any(dim=1).float().mean()), 6),
        "top5": round(float((top.cpu() == labels[:, None].cpu()).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def evaluate(model, loader, device):
    model.eval()
    logits_all = []
    labels_all = []
    sample_ids = []
    signer_ids = []
    started = time.perf_counter()
    with torch.inference_mode():
        for videos, labels, batch_ids, batch_signers in loader:
            videos = videos.to(device, non_blocking=True)
            logits_all.append(model(videos).float().cpu())
            labels_all.append(labels)
            sample_ids.extend(batch_ids)
            signer_ids.extend(batch_signers)
    elapsed = time.perf_counter() - started
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    return logits, labels, metrics(logits, labels), 1000.0 * elapsed / len(labels), sample_ids, signer_ids


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--test", action="store_true", help="Evaluate the frozen selected checkpoint on test. Normally disabled.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(MANIFEST)
    train_df = manifest[manifest["split"] == "train"].reset_index(drop=True)
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)

    train_set = VieSignVideoDataset(train_df, "train", augment=True)
    val_set = VieSignVideoDataset(val_df, "val", augment=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    weights = R2Plus1D_18_Weights.KINETICS400_V1
    model = r2plus1d_18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 420)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = OUT_DIR / f"r2plus1d18_seed{args.seed}_best.pt"

    best_score = -1.0
    stale = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for videos, labels, _, _ in train_loader:
            videos = videos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(videos)
                loss = nn.functional.cross_entropy(logits, labels, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(labels)
            sample_count += len(labels)
        scheduler.step()

        _, _, val_metrics, val_latency, _, _ = evaluate(model, val_loader, device)
        score = 0.5 * val_metrics["top1"] + 0.5 * val_metrics["macro_f1"]
        record = {"epoch": epoch, "train_loss": loss_sum / sample_count, "validation": val_metrics, "validation_score": round(score, 6), "validation_latency_ms": round(val_latency, 3)}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

        if score > best_score:
            best_score = score
            stale = 0
            torch.save({"model_state_dict": model.state_dict(), "architecture": "torchvision_r2plus1d_18_kinetics400", "seed": args.seed, "epoch": epoch, "val_metrics": val_metrics, "validation_score": score, "num_classes": 420, "frame_size": 112, "num_frames": 16}, best_path)
        else:
            stale += 1
        if stale >= args.patience:
            break

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = None
    test_latency = None
    test_per_signer = None
    test_per_class = None
    if args.test:
        test_loader = DataLoader(VieSignVideoDataset(test_df, "test", augment=False), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
        test_logits, test_labels, test_metrics, test_latency, test_ids, test_signers = evaluate(model, test_loader, device)
        predictions = test_logits.argmax(dim=1).cpu().numpy()
        true = test_labels.cpu().numpy()
        signer_frame = pd.DataFrame({"signer": test_signers, "correct": (predictions == true).astype(float)})
        test_per_signer = signer_frame.groupby("signer")["correct"].agg(["count", "mean"]).reset_index().to_dict("records")
        precision, recall, f1, support = precision_recall_fscore_support(true, predictions, labels=np.arange(420), zero_division=0)
        test_per_class = {
            str(i): {"precision": round(float(precision[i]), 6), "recall": round(float(recall[i]), 6), "f1": round(float(f1[i]), 6), "support": int(support[i])}
            for i in range(420)
        }

    result = {
        "architecture": "R(2+1)D-18 pretrained on Kinetics-400, 420-class VieSign head",
        "seed": args.seed,
        "data": {"dataset": "VieSign-10K", "train": len(train_df), "validation": len(val_df), "test": len(test_df), "classes": 420},
        "training": {"epochs_completed": len(history), "lr": args.lr, "weight_decay": args.weight_decay, "batch_size": args.batch_size, "mixed_precision": device.type == "cuda", "train_seconds": round(time.perf_counter() - started, 2), "test_was_used_for_selection": False, "test_evaluated": args.test},
        "validation": checkpoint["val_metrics"],
        "validation_score": checkpoint["validation_score"],
        "test": test_metrics,
        "test_latency_ms_per_sample": test_latency,
        "test_per_signer": test_per_signer,
        "test_per_class": test_per_class,
        "checkpoint": str(best_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256(best_path),
        "history": history,
    }
    report_path = REPORT_DIR / f"r2plus1d18_seed{args.seed}.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("history", "test_per_class")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
