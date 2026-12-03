#!/usr/bin/env python3
"""Cross-dataset RGB Temporal Transformer on VieSign, SignConnect, and ViSignLanguage."""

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

from scripts.training.train_sign_recognition_model import TransferVSLClassifier, sample_video_frames
from scripts.training.train_rgb_temporal_transformer import RGBTemporalTransformer

ROOT = Path(__file__).resolve().parents[2]
VIESIGN_CACHE = ROOT / "data/processed/rgb_frame_features_resnet50_train_val_v1.pt"
VIESIGN_MANIFEST = ROOT / "data/processed/islr_manifest.csv"
ADAPTER = ROOT / "adapters/research_video/crossdataset_rgb_manifest.csv"
RGB_CHECKPOINT = ROOT / "checkpoints_combined_resnet50/sign_model_best.pt"
OUT_DIR = ROOT / "research_checkpoints/rgb_crossdataset_full"
REPORT_DIR = ROOT / "research_reports/rgb_crossdataset_full"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def extract_features(df):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(RGB_CHECKPOINT, map_location="cpu", weights_only=False)
    extractor = TransferVSLClassifier(num_classes=420, hidden_dim=256, dropout=0.0, backbone="resnet50")
    extractor.load_state_dict({k: v.float() for k, v in checkpoint["model_state_dict"].items()})
    extractor.spatial_backbone.to(device).eval()
    features = torch.empty((len(df), 16, 2048), dtype=torch.float16)
    for index, row in df.reset_index(drop=True).iterrows():
        path = ROOT / row["video_path"]
        frames = sample_video_frames(str(path), num_frames=16, frame_size=224, is_train=False)
        normalized = (frames.astype(np.float32) / 255.0 - MEAN) / STD
        tensor = torch.from_numpy(normalized).permute(0, 3, 1, 2)
        batches = []
        with torch.inference_mode():
            for start in range(0, 16, 32):
                batch = tensor[start:start + 32].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    batches.append(extractor.forward_features(batch).half().cpu())
        features[index] = torch.cat(batches)
        if (index + 1) % 100 == 0:
            print(f"[extract external] {index + 1}/{len(df)}", flush=True)
    return features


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


def evaluate(model, features, labels, device, batch_size=64):
    model.eval(); parts = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            parts.append(model(features[start:start + batch_size].to(device)).float().cpu())
    elapsed = 1000.0 * (time.perf_counter() - started) / len(features)
    logits = torch.cat(parts)
    return logits, metrics(logits.softmax(dim=1), labels), elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vie_cache = torch.load(VIESIGN_CACHE, map_location="cpu", weights_only=False)
    vie_features = vie_cache["features"].float()
    vie_labels = vie_cache["labels"].long()
    vie_splits = np.asarray(vie_cache["splits"])
    vie_train = torch.from_numpy(vie_splits == "train")
    vie_val = torch.from_numpy(vie_splits == "val")

    external = pd.read_csv(ADAPTER)
    external_train = external[external["split"] == "train"].reset_index(drop=True)
    cache_path = ROOT / "data/processed/crossdataset_rgb_full_features.pt"
    if cache_path.exists():
        external_cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        external_features = external_cache["features"]
        external_labels = external_cache["labels"]
    else:
        external_features = extract_features(external_train)
        external_labels = torch.tensor(external_train["class_id"].astype(int).to_numpy(), dtype=torch.long)
        torch.save({"features": external_features, "labels": external_labels, "sample_ids": external_train["sample_id"].tolist()}, cache_path)

    x_train = torch.cat([vie_features[vie_train], external_features], dim=0)
    y_train = torch.cat([vie_labels[vie_train], external_labels], dim=0)
    x_val = vie_features[vie_val]
    y_val = vie_labels[vie_val]

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True, pin_memory=True)
    model = RGBTemporalTransformer(feature_dim=2048, hidden_dim=512, seq_len=16, num_classes=420).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    OUT_DIR.mkdir(parents=True, exist_ok=True); REPORT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = OUT_DIR / f"rgb_temporal_crossdataset_full_seed{args.seed}_best.pt"
    counts = torch.bincount(y_train, minlength=420).float().clamp_min(1)
    log_prior = counts.log().to(device)
    best_score = -1.0; stale = 0; history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train(); loss_sum = 0.0; sample_count = 0
        for features, labels in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if np.random.rand() < 0.5:
                features[:, np.random.randint(0, features.shape[1])] = 0
            features = features + 0.01 * torch.randn_like(features)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(features)
                loss = F.cross_entropy(logits + log_prior[None, :], labels, label_smoothing=0.05)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            loss_sum += float(loss.detach()) * len(labels); sample_count += len(labels)
        scheduler.step()
        _, val_metrics, val_latency = evaluate(model, x_val, y_val, device, args.batch_size)
        score = 0.5 * val_metrics["top1"] + 0.5 * val_metrics["macro_f1"]
        history.append({"epoch": epoch, "train_loss": loss_sum / sample_count, "validation": val_metrics, "validation_score": round(score, 6), "latency_ms_per_sample": round(val_latency, 3)})
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
        if score > best_score:
            best_score = score; stale = 0
            torch.save({"architecture": "VieSign+SignConnect+ViSignLanguage RGB Temporal Transformer", "seed": args.seed, "epoch": epoch, "model_state_dict": model.state_dict(), "val_metrics": val_metrics, "validation_score": score, "num_classes": 420}, best_path)
        else:
            stale += 1
        if stale >= args.patience:
            break

    result = {
        "architecture": "Frozen ResNet50 frame embeddings + 2-layer Temporal Transformer",
        "datasets": ["VieSign-10K", "SignConnect", "ViSignLanguage-Video"],
        "seed": args.seed,
        "data": {"vie_sign_train": int(vie_train.sum()), "external_train": len(external_train), "vie_sign_validation": int(vie_val.sum()), "external_validation_excluded": int((external["split"] == "val").sum()), "classes": 420},
        "training": {"epochs_completed": len(history), "lr": 5e-4, "weight_decay": 1e-3, "batch_size": args.batch_size, "train_seconds": round(time.perf_counter() - started, 2), "test_evaluated": False},
        "validation": torch.load(best_path, map_location="cpu", weights_only=False)["val_metrics"],
        "validation_score": round(best_score, 6),
        "checkpoint": str(best_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256(best_path),
        "history": history,
    }
    report = REPORT_DIR / f"rgb_temporal_crossdataset_full_seed{args.seed}.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
