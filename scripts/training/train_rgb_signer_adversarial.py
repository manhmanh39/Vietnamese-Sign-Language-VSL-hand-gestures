#!/usr/bin/env python3
"""Pilot signer-invariant RGB temporal learning on cached train/validation features."""

import argparse
import hashlib
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from scripts.training.train_rgb_temporal_transformer import RGBTemporalTransformer

ROOT = Path(__file__).resolve().parents[2]
FEATURE_CACHE = ROOT / "data/processed/rgb_frame_features_resnet50_train_val_v1.pt"
MANIFEST = ROOT / "data/processed/islr_manifest.csv"
OUT_DIR = ROOT / "research_checkpoints/rgb_signer_adversarial"
REPORT_DIR = ROOT / "research_reports/rgb_signer_adversarial"


class ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, strength):
        ctx.strength = strength
        return features.view_as(features)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.strength * gradient, None


class SignerAdversarialRGB(nn.Module):
    def __init__(self, num_signers: int):
        super().__init__()
        self.recognizer = RGBTemporalTransformer()
        self.signer_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_signers),
        )

    def forward(self, features: torch.Tensor, strength: float):
        representation = self.recognizer.forward_embedding(features)
        class_weights = F.normalize(self.recognizer.class_weights, dim=-1)
        class_logits = 16.0 * representation @ class_weights.t()
        signer_logits = self.signer_head(
            ReverseGradient.apply(representation, strength)
        )
        return class_logits, signer_logits


class GpuTelemetry:
    def __init__(self):
        self._stop = threading.Event()
        self._samples = []
        self._error: Optional[BaseException] = None
        self._thread: Optional[threading.Thread] = None
        self.available = shutil.which("nvidia-smi") is not None

    def start(self):
        if self.available:
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()

    def finish(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
        if self._error is not None:
            raise RuntimeError("GPU telemetry sampling failed.") from self._error
        return self._samples

    def _sample(self):
        try:
            while not self._stop.wait(1.0):
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--id=0",
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    check=True,
                    text=True,
                )
                utilization, memory_used = (
                    float(value.strip()) for value in result.stdout.split(",", 1)
                )
                self._samples.append(
                    {"utilization_percent": utilization, "memory_used_mb": memory_used}
                )
        except BaseException as exc:
            self._error = exc
            self._stop.set()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def classification_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    predictions = logits.argmax(dim=1)
    top = logits.topk(5, dim=1).indices
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels.numpy(), predictions.numpy(), average="macro", zero_division=0
    )
    return {
        "top1": round(float((predictions == labels).float().mean()), 6),
        "top3": round(float((top[:, :3] == labels[:, None]).any(dim=1).float().mean()), 6),
        "top5": round(float((top == labels[:, None]).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def evaluate(
    model: SignerAdversarialRGB,
    features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int,
    strength: float,
) -> Dict[str, float]:
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = features[start : start + batch_size].to(device)
            class_logits, _ = model(batch, strength)
            parts.append(class_logits.float().cpu())
    return classification_metrics(torch.cat(parts), labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strength", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    args = parser.parse_args()
    if not 0.0 <= args.strength <= 1.0:
        raise ValueError("--strength must be between 0 and 1.")
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        raise ValueError("epochs, patience, and batch-size must be positive.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(0)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cache = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=False)
    manifest = pd.read_csv(MANIFEST)
    train_val = manifest.loc[manifest["split"].isin(("train", "val"))].reset_index(drop=True)
    if cache["sample_ids"] != train_val["sample_id"].tolist():
        raise ValueError("RGB feature cache does not align with the train/validation manifest.")
    if cache["splits"] != train_val["split"].tolist():
        raise ValueError("RGB feature cache split labels do not match the manifest.")

    signer_rows = manifest.loc[
        manifest["dataset_id"].eq("VieSign-10K"),
        ["sample_id", "signer_id", "split"],
    ]
    joined = train_val[["sample_id", "split"]].merge(
        signer_rows,
        on="sample_id",
        how="left",
        suffixes=("_cache", "_signer"),
        validate="one_to_one",
    )
    known_signers = joined["signer_id"].notna()
    if (
        joined.loc[known_signers, "split_cache"]
        != joined.loc[known_signers, "split_signer"]
    ).any():
        raise ValueError("Signer metadata split disagrees with the feature cache.")

    split_names = np.asarray(cache["splits"])
    train_mask = split_names == "train"
    val_mask = split_names == "val"
    train_signer_ids = sorted(
        joined.loc[
            train_mask & known_signers.to_numpy(), "signer_id"
        ].astype(str).unique()
    )
    val_signer_ids = set(
        joined.loc[
            val_mask & known_signers.to_numpy(), "signer_id"
        ].astype(str).unique()
    )
    if not train_signer_ids or not val_signer_ids:
        raise ValueError("Verified train and validation signer labels are required.")
    if set(train_signer_ids) & val_signer_ids:
        raise ValueError("Verified signer identities leak between train and validation.")
    signer_to_index = {signer_id: index for index, signer_id in enumerate(train_signer_ids)}
    signer_targets = np.full(len(train_val), -1, dtype=np.int64)
    for row_index, signer_id in enumerate(joined["signer_id"]):
        if pd.notna(signer_id) and split_names[row_index] == "train":
            signer_targets[row_index] = signer_to_index[str(signer_id)]

    features = cache["features"].float()
    labels = cache["labels"].long()
    x_train = features[train_mask]
    y_train = labels[train_mask]
    signer_train = torch.from_numpy(signer_targets[train_mask])
    x_val = features[val_mask]
    y_val = labels[val_mask]
    train_loader = DataLoader(
        TensorDataset(x_train, y_train, signer_train),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )

    model = SignerAdversarialRGB(num_signers=len(train_signer_ids)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    class_prior = torch.bincount(y_train, minlength=420).float().clamp_min(1).log().to(device)
    known_train = signer_train >= 0
    signer_counts = torch.bincount(
        signer_train[known_train], minlength=len(train_signer_ids)
    ).float()
    signer_weights = signer_counts.sum() / (
        len(train_signer_ids) * signer_counts.clamp_min(1)
    )
    signer_weights = signer_weights.to(device)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"rgb_temporal_grl{args.strength:g}_seed{args.seed}"
    checkpoint_path = OUT_DIR / f"{stem}_best.pt"
    best_score = -1.0
    stale_epochs = 0
    history = []
    started = time.perf_counter()
    telemetry = GpuTelemetry()
    telemetry.start()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        signer_loss_sum = 0.0
        signer_examples = 0
        for batch_features, class_targets, signer_targets_batch in train_loader:
            batch_features = batch_features.to(device, non_blocking=True)
            class_targets = class_targets.to(device, non_blocking=True)
            signer_targets_batch = signer_targets_batch.to(device, non_blocking=True)
            if np.random.rand() < 0.5:
                drop_index = np.random.randint(0, batch_features.shape[1])
                batch_features[:, drop_index] = 0
            batch_features = batch_features + 0.01 * torch.randn_like(batch_features)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                class_logits, signer_logits = model(batch_features, args.strength)
                class_loss = F.cross_entropy(
                    class_logits + class_prior[None, :],
                    class_targets,
                    label_smoothing=0.05,
                )
                has_signer = signer_targets_batch >= 0
                if has_signer.any():
                    signer_loss = F.cross_entropy(
                        signer_logits[has_signer],
                        signer_targets_batch[has_signer],
                        weight=signer_weights,
                    )
                    loss = class_loss + signer_loss
                    signer_loss_sum += float(signer_loss.detach()) * int(has_signer.sum())
                    signer_examples += int(has_signer.sum())
                else:
                    loss = class_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(class_loss.detach()) * len(class_targets)
        scheduler.step()

        validation = evaluate(
            model, x_val, y_val, device, args.batch_size, args.strength
        )
        score = 0.5 * validation["top1"] + 0.5 * validation["macro_f1"]
        record = {
            "epoch": epoch,
            "train_class_loss": round(loss_sum / len(y_train), 6),
            "train_signer_loss": round(
                signer_loss_sum / max(1, signer_examples), 6
            ),
            "validation": validation,
            "validation_score": round(score, 6),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

        if score > best_score:
            best_score = score
            stale_epochs = 0
            torch.save(
                {
                    "architecture": "RGB temporal Transformer with signer GRL",
                    "seed": args.seed,
                    "strength": args.strength,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "validation": validation,
                    "feature_cache_sha256": sha256(FEATURE_CACHE),
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    elapsed = time.perf_counter() - started
    telemetry_samples = telemetry.finish()
    gpu_utilization = [
        sample["utilization_percent"] for sample in telemetry_samples
    ]
    result = {
        "architecture": "Frozen ResNet50 RGB frame features + temporal Transformer + signer GRL",
        "protocol": {
            "selection": "validation mean of Top-1 and Macro-F1",
            "frozen_test_used": False,
            "signer_loss_uses": "verified VieSign-10K train signers only",
            "signer_split_overlap": 0,
            "unknown_external_signers_excluded_from_signer_loss": True,
        },
        "data": {
            "train_samples": int(train_mask.sum()),
            "validation_samples": int(val_mask.sum()),
            "signer_labeled_train_samples": int(known_train.sum()),
            "train_signers": len(train_signer_ids),
            "validation_signers_held_out": len(val_signer_ids),
            "classes": 420,
        },
        "training": {
            "seed": args.seed,
            "gradient_reversal_strength": args.strength,
            "epochs_completed": len(history),
            "batch_size": args.batch_size,
            "train_seconds": round(elapsed, 3),
            "samples_per_second": round(len(y_train) * len(history) / elapsed, 3),
            "gpu_utilization_mean_percent": (
                round(float(np.mean(gpu_utilization)), 2) if gpu_utilization else None
            ),
            "gpu_utilization_max_percent": (
                round(float(np.max(gpu_utilization)), 2) if gpu_utilization else None
            ),
            "gpu_telemetry_samples": len(telemetry_samples),
            "gpu_peak_memory_allocated_mb": (
                round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
                if device.type == "cuda"
                else None
            ),
            "gpu_peak_memory_reserved_mb": (
                round(torch.cuda.max_memory_reserved(0) / (1024**2), 2)
                if device.type == "cuda"
                else None
            ),
            "test_evaluated": False,
        },
        "validation": torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )["validation"],
        "validation_score": round(best_score, 6),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "history": history,
    }
    report_path = REPORT_DIR / f"{stem}.json"
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in result.items() if key != "history"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
