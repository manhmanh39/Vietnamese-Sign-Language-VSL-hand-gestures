#!/usr/bin/env python3
"""Leave-one-signer-out Pose Temporal TCN pilot on VieSign-10K."""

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
from torch.utils.data import DataLoader, TensorDataset

from scripts.training.train_pose_temporal_transformer import PoseTemporalTCN, load_features, validation_score

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/processed/skeleton_viesign10k/skeleton_viesign10k_manifest.csv"
OUT_DIR = ROOT / "research_checkpoints/pose_loso"
REPORT_DIR = ROOT / "research_reports/pose_loso"


def metrics(probabilities, labels):
    predictions = probabilities.argmax(dim=1)
    top = probabilities.topk(5, dim=1).indices
    _, _, macro_f1, _ = precision_recall_fscore_support(labels.numpy(), predictions.numpy(), average="macro", zero_division=0)
    return {
        "top1": round(float((predictions == labels).float().mean()), 6),
        "top3": round(float((top[:, :3] == labels[:, None]).any(dim=1).float().mean()), 6),
        "top5": round(float((top == labels[:, None]).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout-signer", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    skeleton = pd.read_csv(MANIFEST)
    source = pd.read_csv(ROOT / "data/processed/islr_manifest.csv")
    signer_map = source[["sample_id", "signer_id"]].drop_duplicates()
    skeleton = skeleton.merge(signer_map, on="sample_id", how="left")

    heldout = int(args.heldout_signer)
    train_df = skeleton[(skeleton["split"] == "train") & (skeleton["signer_id"] != heldout)].reset_index(drop=True)
    val_df = skeleton[(skeleton["split"] == "val") & (skeleton["signer_id"] != heldout)].reset_index(drop=True)
    heldout_df = skeleton[skeleton["signer_id"] == heldout].reset_index(drop=True)

    x_train = load_features(train_df)
    y_train = torch.tensor(train_df["class_id"].astype(int).to_numpy(), dtype=torch.long)
    x_val = load_features(val_df)
    y_val = torch.tensor(val_df["class_id"].astype(int).to_numpy(), dtype=torch.long)

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
    model = PoseTemporalTCN(num_classes=420).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    OUT_DIR.mkdir(parents=True, exist_ok=True); REPORT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = OUT_DIR / f"pose_tcn_loso_signer{heldout}_seed{args.seed}_best.pt"
    best_score = -1.0; stale = 0; history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); loss_sum = 0.0
        for features, labels in loader:
            features = features.to(device, non_blocking=True); labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward(); optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
        scheduler.step()
        model.eval()
        with torch.inference_mode():
            val_logits = model(x_val.to(device)).float().cpu()
        val_metrics = metrics(val_logits.softmax(dim=1), y_val)
        score = validation_score(val_metrics)
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_df), "validation": val_metrics, "validation_score": round(score, 6)})
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
        if score > best_score:
            best_score = score; stale = 0
            torch.save({"architecture": "Pose Temporal TCN LOSO", "heldout_signer": heldout, "seed": args.seed, "epoch": epoch, "model_state_dict": model.state_dict(), "val_metrics": val_metrics, "validation_score": score}, best_path)
        else:
            stale += 1
        if stale >= args.patience:
            break

    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model_state_dict"]); model.eval()
    heldout_logits_parts = []
    heldout_features = load_features(heldout_df)
    heldout_labels = torch.tensor(heldout_df["class_id"].astype(int).to_numpy(), dtype=torch.long)
    with torch.inference_mode():
        for start in range(0, len(heldout_features), args.batch_size):
            heldout_logits_parts.append(model(heldout_features[start:start + args.batch_size].to(device)).float().cpu())
    heldout_logits = torch.cat(heldout_logits_parts)
    heldout_metrics = metrics(heldout_logits.softmax(dim=1), heldout_labels)

    result = {
        "architecture": "Pose Temporal TCN leave-one-signer-out",
        "heldout_signer": heldout,
        "seed": args.seed,
        "data": {"train_excluding_signer": len(train_df), "validation_excluding_signer": len(val_df), "heldout_signer_samples": len(heldout_df), "classes": int(skeleton["class_id"].nunique())},
        "validation": best["val_metrics"],
        "heldout_signer_test": heldout_metrics,
        "checkpoint": str(best_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256(best_path),
        "history": history,
    }
    report = REPORT_DIR / f"pose_tcn_loso_signer{heldout}_seed{args.seed}.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
