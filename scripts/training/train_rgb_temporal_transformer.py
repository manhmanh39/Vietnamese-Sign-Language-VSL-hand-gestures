#!/usr/bin/env python3
"""Train a temporal Transformer over frozen ImageNet ResNet50 frame features."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from scripts.training.train_sign_recognition_model import TransferVSLClassifier, sample_video_frames

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "processed" / "islr_manifest.csv"
RGB_CHECKPOINT_PATH = ROOT / "checkpoints_combined_resnet50" / "sign_model_best.pt"
FEATURE_CACHE_PATH = ROOT / "data" / "processed" / "rgb_frame_features_resnet50_train_val_v1.pt"
CURRENT_BEST_PATH = ROOT / "reports" / "pose_tcn_ensemble_eval.json"
CHECKPOINT_DIR = ROOT / "checkpoints_rgb_temporal_transformer"
REPORT_PATH = ROOT / "reports" / "rgb_temporal_transformer_pilot.json"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


class RGBTemporalTransformer(nn.Module):
    def __init__(self, feature_dim: int = 2048, hidden_dim: int = 512, seq_len: int = 16, num_classes: int = 420):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.position = nn.Parameter(torch.empty(1, seq_len, hidden_dim))
        self.class_token = nn.Parameter(torch.empty(1, 1, hidden_dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.trunc_normal_(self.class_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 2,
            dropout=0.25,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, norm=nn.LayerNorm(hidden_dim))
        self.class_weights = nn.Parameter(torch.randn(num_classes, hidden_dim) * 0.02)

    def forward_embedding(self, features: torch.Tensor) -> torch.Tensor:
        tokens = self.project(features)
        tokens = tokens + self.position[:, :tokens.shape[1]]
        class_token = self.class_token.expand(tokens.shape[0], -1, -1)
        return self.encoder(torch.cat([class_token, tokens], dim=1))[:, 0]

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        encoded = self.forward_embedding(features)
        return 16.0 * (F.normalize(encoded, dim=-1) @ F.normalize(self.class_weights, dim=-1).t())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_features(df: pd.DataFrame, device: torch.device, batch_frames: int = 32) -> torch.Tensor:
    checkpoint = torch.load(RGB_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    extractor = TransferVSLClassifier(
        num_classes=int(checkpoint["num_classes"]),
        hidden_dim=int(checkpoint.get("hidden_dim", 256)),
        dropout=0.0,
        backbone=checkpoint.get("backbone", "resnet50"),
    )
    extractor.load_state_dict({key: value.float() for key, value in checkpoint["model_state_dict"].items()})
    extractor.spatial_backbone.to(device).eval()

    all_features = torch.empty((len(df), 16, 2048), dtype=torch.float16)
    for row_index, row in df.reset_index(drop=True).iterrows():
        frames = sample_video_frames(
            str(ROOT / row["video_path"]),
            num_frames=16,
            frame_size=int(checkpoint.get("frame_size", 224)),
            is_train=False,
        )
        normalized = (frames.astype(np.float32) / 255.0 - MEAN - 0.0) / STD
        frame_tensor = torch.from_numpy(normalized).permute(0, 3, 1, 2)
        feature_batches = []
        with torch.inference_mode():
            for start in range(0, len(frame_tensor), batch_frames):
                batch = frame_tensor[start:start + batch_frames].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    feature_batches.append(extractor.forward_features(batch).half().cpu())
        all_features[row_index] = torch.cat(feature_batches)
        if (row_index + 1) % 500 == 0:
            print(f"[extract] {row_index + 1}/{len(df)} clips", flush=True)
    return all_features


def score(metrics: Dict[str, float]) -> float:
    return 0.5 * metrics["top1"] + 0.5 * metrics["macro_f1"]


def compute_metrics(probabilities: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    predictions = probabilities.argmax(dim=1)
    labels_np = labels.numpy()
    predictions_np = predictions.numpy()
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels_np, predictions_np, average="macro", zero_division=0
    )
    top = probabilities.topk(5, dim=1).indices
    return {
        "top1": round(float((predictions == labels).float().mean()), 6),
        "top3": round(float((top[:, :3] == labels[:, None]).any(dim=1).float().mean()), 6),
        "top5": round(float((top == labels[:, None]).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def evaluate(model: nn.Module, features: torch.Tensor, labels: torch.Tensor, device: torch.device, batch_size: int):
    parts = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            parts.append(model(features[start:start + batch_size].to(device)).float().cpu())
    latency_ms = (time.perf_counter() - started) * 1000.0 / len(features)
    logits = torch.cat(parts)
    return logits, compute_metrics(logits.softmax(dim=1), labels), latency_ms


def atomic_save(value: Dict, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary_path)
    os.replace(temporary_path, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if not FEATURE_CACHE_PATH.exists():
        manifest = pd.read_csv(MANIFEST_PATH)
        train_val = manifest[manifest["split"].isin(("train", "val"))].reset_index(drop=True)
        features = extract_features(train_val, device)
        cache = {
            "features": features,
            "sample_ids": train_val["sample_id"].tolist(),
            "labels": torch.tensor(train_val["class_id"].astype(int).to_numpy(), dtype=torch.long),
            "splits": train_val["split"].tolist(),
            "manifest_sha256": sha256(MANIFEST_PATH),
            "rgb_checkpoint_sha256": sha256(RGB_CHECKPOINT_PATH),
            "num_frames": 16,
            "frame_size": 224,
            "features_dtype": "float16",
        }
        temporary_path = FEATURE_CACHE_PATH.with_suffix(".tmp")
        torch.save(cache, temporary_path)
        os.replace(temporary_path, FEATURE_CACHE_PATH)
    cache = torch.load(FEATURE_CACHE_PATH, map_location="cpu", weights_only=False)
    manifest = pd.read_csv(MANIFEST_PATH)
    expected = manifest[manifest["split"].isin(("train", "val"))].reset_index(drop=True)
    if cache["sample_ids"] != expected["sample_id"].tolist() or cache["splits"] != expected["split"].tolist():
        raise ValueError("RGB frame-feature cache does not align with the train/validation manifest.")
    labels = cache["labels"].long()
    split_names = np.asarray(cache["splits"])
    train_mask = torch.from_numpy(split_names == "train")
    val_mask = torch.from_numpy(split_names == "val")
    x_train, y_train = cache["features"][train_mask].float(), labels[train_mask]
    x_val, y_val = cache["features"][val_mask].float(), labels[val_mask]

    train_counts = torch.bincount(y_train, minlength=420).float().clamp_min(1)
    log_prior = train_counts.log().to(device)
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    model = RGBTemporalTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = CHECKPOINT_DIR / f"rgb_temporal_transformer_seed{args.seed}_best.pt"

    best_score, best_epoch, stale_epochs = -1.0, 0, 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, samples = 0.0, 0
        for features_batch, labels_batch in loader:
            features_batch = features_batch.to(device, non_blocking=True)
            labels_batch = labels_batch.to(device, non_blocking=True)
            if np.random.rand() < 0.5:
                drop_index = np.random.randint(0, features_batch.shape[1])
                features_batch[:, drop_index] = 0
            features_batch = features_batch + 0.01 * torch.randn_like(features_batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(features_batch)
                loss = F.cross_entropy(logits + log_prior[None, :], labels_batch, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(labels_batch)
            samples += len(labels_batch)
        scheduler.step()

        model.eval()
        val_logits, val_metrics, _ = evaluate(model, x_val, y_val, device, args.batch_size)
        current_score = score(val_metrics)
        history.append({"epoch": epoch, "train_loss": loss_sum / samples, **val_metrics})
        print(
            f"epoch={epoch:03d} loss={loss_sum / samples:.4f} "
            f"val_top1={val_metrics['top1']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}",
            flush=True,
        )
        if current_score > best_score:
            best_score, best_epoch, stale_epochs = current_score, epoch, 0
            atomic_save(
                {"epoch": epoch, "seed": args.seed, "model_state_dict": model.state_dict(), "val_metrics": val_metrics},
                best_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    model.eval()
    val_logits, val_metrics, inference_ms = evaluate(model, x_val, y_val, device, args.batch_size)
    current_best = json.loads(CURRENT_BEST_PATH.read_text(encoding="utf-8"))["validation"]
    candidate_score = score(val_metrics)
    baseline_score = score(current_best)
    result = {
        "architecture": "Frozen ImageNet ResNet50 frame embeddings + 2-layer temporal Transformer",
        "data": {"train": len(x_train), "validation": len(x_val), "classes": 420, "test_loaded": False},
        "training": {
            "seed": args.seed,
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "train_seconds": round(time.perf_counter() - started, 2),
            "batch_size": args.batch_size,
            "mixed_precision": device.type == "cuda",
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else None,
        },
        "validation": val_metrics,
        "current_best_validation": current_best,
        "validation_score": round(candidate_score, 6),
        "current_best_score": round(baseline_score, 6),
        "inference_ms_per_sample": round(inference_ms, 3),
        "test_evaluated": False,
        "checkpoint": str(best_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256(best_path),
        "feature_cache_sha256": sha256(FEATURE_CACHE_PATH),
        "rgb_backbone_sha256": sha256(RGB_CHECKPOINT_PATH),
        "history": history,
    }
    REPORT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    main()