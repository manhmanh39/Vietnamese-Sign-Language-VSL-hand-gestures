#!/usr/bin/env python3
"""Pilot a frame-token Transformer for isolated VSL skeleton recognition."""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from scripts.training.train_phase5a_imbalance import gpu_spatial_augment
from scripts.training.train_skeleton_stgcn_dg import augment_and_normalize

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
RGB_CACHE_PATH = ROOT / "data" / "processed" / "fusion_feature_cache.pt"
BASELINE_PATH = ROOT / "reports" / "rgb_stgcn_ensemble_eval.json"
CHECKPOINT_DIR = ROOT / "checkpoints_temporal_transformer"
REPORT_PATH = ROOT / "reports" / "pose_temporal_transformer_pilot.json"


class PoseTemporalTransformer(nn.Module):
    def __init__(self, num_classes: int = 420, hidden_dim: int = 256, seq_len: int = 32):
        super().__init__()
        self.frame_projection = nn.Sequential(
            nn.Linear(75 * 7, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.position_embedding = nn.Parameter(torch.empty(1, seq_len, hidden_dim))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 3,
            dropout=0.25,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=3,
            norm=nn.LayerNorm(hidden_dim),
            enable_nested_tensor=False,
        )
        self.temporal_pool = nn.Linear(hidden_dim, 1)
        self.class_weights = nn.Parameter(torch.randn(num_classes, hidden_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, joints, channels = x.shape
        valid = x[:, :, :, 2].amax(dim=2) > 0.1
        empty = ~valid.any(dim=1)
        if empty.any():
            valid[empty, 0] = True

        tokens = self.frame_projection(x.reshape(batch, steps, joints * channels))
        tokens = tokens + self.position_embedding[:, :steps]
        tokens = self.encoder(tokens, src_key_padding_mask=~valid)
        scores = self.temporal_pool(tokens).squeeze(-1).masked_fill(~valid, -1e4)
        pooled = (tokens * scores.softmax(dim=1).unsqueeze(-1)).sum(dim=1)
        features = F.normalize(pooled, dim=-1)
        weights = F.normalize(self.class_weights, dim=-1)
        return 16.0 * (features @ weights.t())


class TemporalConvResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, hidden_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dropout(F.gelu(self.norm1(self.conv1(x))))
        x = self.norm2(self.conv2(x))
        return F.gelu(x + residual)


class PoseTemporalTCN(nn.Module):
    def __init__(self, num_classes: int = 420, hidden_dim: int = 256):
        super().__init__()
        self.frame_projection = nn.Sequential(
            nn.Linear(75 * 7, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.temporal_blocks = nn.Sequential(
            *(TemporalConvResidualBlock(hidden_dim, dilation) for dilation in (1, 2, 4, 8))
        )
        self.temporal_pool = nn.Linear(hidden_dim, 1)
        self.class_weights = nn.Parameter(torch.randn(num_classes, hidden_dim) * 0.02)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, joints, channels = x.shape
        valid = x[:, :, :, 2].amax(dim=2) > 0.1
        empty = ~valid.any(dim=1)
        if empty.any():
            valid[empty, 0] = True

        tokens = self.frame_projection(x.reshape(batch, steps, joints * channels))
        temporal = self.temporal_blocks(tokens.transpose(1, 2)).transpose(1, 2)
        scores = self.temporal_pool(temporal).squeeze(-1).masked_fill(~valid, -1e4)
        pooled = (temporal * scores.softmax(dim=1).unsqueeze(-1)).sum(dim=1)
        return F.normalize(pooled, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        weights = F.normalize(self.class_weights, dim=-1)
        return 16.0 * (features @ weights.t())


def load_features(df: pd.DataFrame) -> torch.Tensor:
    values = [
        augment_and_normalize(
            np.load(ROOT / relative_path)["keypoints"],
            seq_len=32,
            is_train=False,
            aug_mode="none",
        )
        for relative_path in df["skeleton_path"]
    ]
    return torch.from_numpy(np.stack(values))


def collect_logits(model: nn.Module, features: torch.Tensor, device: torch.device, batch_size: int) -> Tuple[torch.Tensor, float]:
    logits = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            logits.append(model(features[start:start + batch_size].to(device, non_blocking=True)).float().cpu())
    elapsed_ms = (time.perf_counter() - started) * 1000.0 / len(features)
    return torch.cat(logits), elapsed_ms


def probability_metrics(probabilities: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    predictions = probabilities.argmax(dim=1)
    labels_np = labels.numpy()
    pred_np = predictions.numpy()
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels_np, pred_np, average="macro", zero_division=0
    )
    top = probabilities.topk(5, dim=1).indices
    return {
        "top1": round(float((predictions == labels).float().mean()), 6),
        "top3": round(float((top[:, :3] == labels[:, None]).any(dim=1).float().mean()), 6),
        "top5": round(float((top == labels[:, None]).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def validation_score(metrics: Dict[str, float]) -> float:
    return 0.5 * metrics["top1"] + 0.5 * metrics["macro_f1"]


def atomic_save(value: Dict, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary_path)
    os.replace(temporary_path, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--architecture", choices=("transformer", "tcn"), default="transformer")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    manifest = pd.read_csv(MANIFEST_PATH)
    feature_manifest = manifest
    if args.validation_only:
        feature_manifest = manifest[manifest["split"].isin(("train", "val"))].reset_index(drop=True)
    all_features = load_features(feature_manifest)
    labels = torch.tensor(feature_manifest["class_id"].astype(int).to_numpy(), dtype=torch.long)
    split_names = feature_manifest["split"].to_numpy()
    split_keys = ("train", "val") if args.validation_only else ("train", "val", "test")
    masks = {name: torch.from_numpy(split_names == name) for name in split_keys}
    x_train, y_train = all_features[masks["train"]], labels[masks["train"]]
    x_val, y_val = all_features[masks["val"]], labels[masks["val"]]
    if not args.validation_only:
        x_test, y_test = all_features[masks["test"]], labels[masks["test"]]

    class_counts = torch.bincount(y_train, minlength=420).float().clamp_min(1)
    log_prior = class_counts.log().to(device)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    model_class = PoseTemporalTransformer if args.architecture == "transformer" else PoseTemporalTCN
    model = model_class().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint_dir = CHECKPOINT_DIR / args.architecture
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    artifact_name = "pose_temporal_transformer" if args.architecture == "transformer" else "pose_temporal_tcn"
    if args.architecture == "transformer":
        report_path = REPORT_PATH
    elif args.validation_only:
        report_path = ROOT / "reports" / f"pose_temporal_tcn_seed{args.seed}_validation.json"
    else:
        report_path = ROOT / "reports" / "pose_temporal_tcn_pilot.json"
    best_path = checkpoint_dir / f"{artifact_name}_seed{args.seed}_best.pt"
    last_path = checkpoint_dir / f"{artifact_name}_seed{args.seed}_last.pt"

    start_epoch, best_score, best_epoch, stale_epochs = 0, -1.0, 0, 0
    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"Cannot resume; checkpoint not found: {last_path}")
        last = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(last["model_state_dict"])
        optimizer.load_state_dict(last["optimizer_state_dict"])
        scheduler.load_state_dict(last["scheduler_state_dict"])
        scaler.load_state_dict(last["scaler_state_dict"])
        start_epoch = int(last["epoch"])
        best_score = float(last["best_score"])
        best_epoch = int(last["best_epoch"])
        stale_epochs = int(last["stale_epochs"])

    started = time.perf_counter()
    history = []
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        loss_sum, sample_count = 0.0, 0
        for x_batch, y_batch in train_loader:
            x_batch = gpu_spatial_augment(x_batch.to(device, non_blocking=True))
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x_batch)
                loss = F.cross_entropy(logits + log_prior.unsqueeze(0), y_batch, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(y_batch)
            sample_count += len(y_batch)
        scheduler.step()

        model.eval()
        val_logits, _ = collect_logits(model, x_val, device, args.batch_size)
        val_metrics = probability_metrics(val_logits.softmax(dim=1), y_val)
        score = validation_score(val_metrics)
        history.append({"epoch": epoch, "train_loss": loss_sum / sample_count, **val_metrics})
        print(
            f"epoch={epoch:03d} loss={loss_sum / sample_count:.4f} "
            f"val_top1={val_metrics['top1']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}",
            flush=True,
        )

        if score > best_score:
            best_score, best_epoch, stale_epochs = score, epoch, 0
            atomic_save(
                {
                    "epoch": epoch,
                    "seed": args.seed,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "selection_score": score,
                },
                best_path,
            )
        else:
            stale_epochs += 1

        atomic_save(
            {
                "epoch": epoch,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "stale_epochs": stale_epochs,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
            },
            last_path,
        )
        if stale_epochs >= args.patience:
            break

    train_seconds = time.perf_counter() - started
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    model.eval()
    val_logits, val_inference_ms = collect_logits(model, x_val, device, args.batch_size)
    test_logits, test_inference_ms = None, None
    if not args.validation_only:
        test_logits, test_inference_ms = collect_logits(model, x_test, device, args.batch_size)

    rgb_cache = torch.load(RGB_CACHE_PATH, map_location="cpu", weights_only=False)
    cache_keep = np.isin(manifest["split"].to_numpy(), split_keys)
    cache_labels = rgb_cache["labels"].long()[cache_keep]
    cache_splits = [split for split, keep in zip(rgb_cache["splits"], cache_keep) if keep]
    if not torch.equal(cache_labels, labels) or cache_splits != list(split_names):
        raise ValueError("RGB cache labels/splits do not align with the skeleton manifest.")
    rgb_probabilities = rgb_cache["rgb_logits"].float()[cache_keep].softmax(dim=1)
    temporal_probabilities = val_logits.softmax(dim=1)
    val_mask = masks["val"]
    candidate_weights = np.linspace(0.0, 1.0, 21)
    val_candidates = {
        float(weight): float(weight) * rgb_probabilities[val_mask]
        + (1.0 - float(weight)) * temporal_probabilities
        for weight in candidate_weights
    }
    selected_rgb_weight = max(
        val_candidates,
        key=lambda weight: validation_score(probability_metrics(val_candidates[weight], y_val)),
    )
    candidate_val_metrics = probability_metrics(val_candidates[selected_rgb_weight], y_val)

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    baseline_score = validation_score(baseline["validation"])
    candidate_score = validation_score(candidate_val_metrics)
    test_evaluated = not args.validation_only and candidate_score > baseline_score
    test_metrics = None
    if test_evaluated:
        test_probabilities = (
            selected_rgb_weight * rgb_probabilities[masks["test"]]
            + (1.0 - selected_rgb_weight) * test_logits.softmax(dim=1)
        )
        test_metrics = probability_metrics(test_probabilities, y_test)

    result = {
        "architecture": (
            "frame-token Pose Temporal Transformer (3 layers, 8 heads, 256 dim)"
            if args.architecture == "transformer"
            else "dilated residual Pose Temporal CNN (4 blocks, dilation 1/2/4/8, 256 dim)"
        ),
        "data": {"samples": len(manifest), "classes": int(manifest["class_id"].nunique())},
        "training": {
            "seed": args.seed,
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "train_seconds": round(train_seconds, 2),
            "batch_size": args.batch_size,
            "mixed_precision": device.type == "cuda",
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else None,
        },
        "validation": {
            "temporal_model_only": probability_metrics(val_logits.softmax(dim=1), y_val),
            "selected_rgb_weight": selected_rgb_weight,
            "rgb_transformer_hybrid": candidate_val_metrics,
            "hybrid_score": round(candidate_score, 6),
            "current_best_hybrid_score": round(baseline_score, 6),
            "inference_ms_per_sample": round(val_inference_ms, 3),
        },
        "test_evaluated": test_evaluated,
        "test": test_metrics,
        "test_inference_ms_per_sample": round(test_inference_ms, 3) if test_evaluated else None,
        "checkpoint": str(best_path.relative_to(ROOT)),
        "history": history,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    main()