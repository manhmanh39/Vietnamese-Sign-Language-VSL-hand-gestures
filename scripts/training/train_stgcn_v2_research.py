#!/usr/bin/env python3
"""Reproducible Anatomical ST-GCN v2 runner with isolated test policy."""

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
from torch.utils.data import DataLoader

from scripts.training.train_skeleton_stgcn_v2 import MANIFEST, SkeletonV2Dataset, AnatomicalSTGCN

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "research_checkpoints/stgcn_v2"
REPORT_DIR = ROOT / "research_reports/stgcn_v2"


def metrics(logits, labels):
    probs = logits.softmax(dim=1)
    predictions = probs.argmax(dim=1)
    top = probs.topk(5, dim=1).indices
    labels_np = labels.cpu().numpy()
    pred_np = predictions.cpu().numpy()
    _, _, macro_f1, _ = precision_recall_fscore_support(labels_np, pred_np, average="macro", zero_division=0)
    return {
        "top1": round(float((predictions == labels).float().mean()), 6),
        "top3": round(float((top[:, :3] == labels[:, None]).any(dim=1).float().mean()), 6),
        "top5": round(float((top == labels[:, None]).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(model, loader, device):
    model.eval()
    started = time.perf_counter()
    logits_parts = []
    label_parts = []
    signer_parts = []
    with torch.inference_mode():
        for features, labels in loader:
            logits_parts.append(model(features.to(device)).float().cpu())
            label_parts.append(labels)
    logits = torch.cat(logits_parts)
    labels = torch.cat(label_parts)
    elapsed_ms = (time.perf_counter() - started) * 1000.0 / len(labels)
    return logits, labels, metrics(logits, labels), elapsed_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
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

    train_loader = DataLoader(SkeletonV2Dataset(train_df, is_train=True), batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(SkeletonV2Dataset(val_df, is_train=False), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = AnatomicalSTGCN(num_classes=420, in_channels=7).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = OUT_DIR / f"stgcn_v2_seed{args.seed}_best.pt"

    best_score = -1.0
    stale = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for features, labels in train_loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            sample_count += len(labels)
        scheduler.step()

        _, _, val_metrics, val_latency = evaluate(model, val_loader, device)
        score = 0.5 * val_metrics["top1"] + 0.5 * val_metrics["macro_f1"]
        history.append({"epoch": epoch, "train_loss": loss_sum / sample_count, "validation": val_metrics, "validation_score": round(score, 6), "latency_ms_per_sample": round(val_latency, 3)})
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
        if score > best_score:
            best_score = score
            stale = 0
            torch.save({"architecture": "AnatomicalSTGCN_v2", "seed": args.seed, "epoch": epoch, "model_state_dict": model.state_dict(), "val_metrics": val_metrics, "validation_score": score, "num_classes": 420, "num_joints": 75, "num_channels": 7}, best_path)
        else:
            stale += 1
        if stale >= args.patience:
            break

    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=False)["model_state_dict"])

    test_metrics = None
    test_latency = None
    test_per_signer = None
    test_per_class = None
    if args.test:
        test_loader = DataLoader(SkeletonV2Dataset(test_df, is_train=False), batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        test_logits, test_labels, test_metrics, test_latency = evaluate(model, test_loader, device)
        predictions = test_logits.argmax(dim=1).cpu().numpy()
        labels = test_labels.cpu().numpy()
        manifest_signers = dict(zip(test_df["sample_id"].astype(str), test_df["signer_id"] if "signer_id" in test_df else ["unknown"] * len(test_df)))
        precision, recall, f1, support = precision_recall_fscore_support(labels, predictions, labels=np.arange(420), zero_division=0)
        test_per_class = {str(i): {"precision": round(float(precision[i]), 6), "recall": round(float(recall[i]), 6), "f1": round(float(f1[i]), 6), "support": int(support[i])} for i in range(420)}

    best = torch.load(best_path, map_location="cpu", weights_only=False)
    result = {
        "architecture": "Anatomical ST-GCN v2",
        "seed": args.seed,
        "data": {"dataset": "VieSign-10K", "train": len(train_df), "validation": len(val_df), "test": len(test_df), "classes": 420, "joints": 75, "channels": 7},
        "training": {"epochs_completed": len(history), "lr": args.lr, "weight_decay": 1e-3, "batch_size": args.batch_size, "mixed_precision": False, "train_seconds": round(time.perf_counter() - started, 2), "test_was_used_for_selection": False, "test_evaluated": args.test},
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
    report_path = REPORT_DIR / f"stgcn_v2_seed{args.seed}.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("history", "test_per_class")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
