#!/usr/bin/env python3
"""Train a pose TCN with adversarial removal of verified VieSign signer identity."""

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

from scripts.training.train_pose_temporal_transformer import PoseTemporalTCN
from scripts.training.train_pose_temporal_uniform_v4 import load_features

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/processed/skeleton_viesign10k/skeleton_viesign10k_manifest.csv"
SOURCE_MANIFEST = ROOT / "data/processed/islr_manifest.csv"
REFERENCE_CHECKPOINT = ROOT / "research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed123_best.pt"
OUT_DIR = ROOT / "research_checkpoints/signer_adversarial"
REPORT_DIR = ROOT / "research_reports/signer_adversarial"


class ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, strength):
        ctx.strength = strength
        return features.view_as(features)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.strength * gradient, None


class SignerAdversarialTCN(nn.Module):
    def __init__(self, num_signers):
        super().__init__()
        self.recognizer = PoseTemporalTCN(num_classes=420)
        self.signer_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_signers),
        )

    def forward(self, features, adversarial_strength):
        representation = self.recognizer.extract_features(features)
        class_weights = F.normalize(self.recognizer.class_weights, dim=-1)
        class_logits = 16.0 * representation @ class_weights.t()
        signer_logits = self.signer_head(
            ReverseGradient.apply(representation, adversarial_strength)
        )
        return class_logits, signer_logits


def metrics(logits, labels):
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


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(model, features, labels, source_names, device, batch_size, strength):
    model.eval()
    logits = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = features[start : start + batch_size].to(device)
            class_logits, _ = model(batch, strength)
            logits.append(class_logits.float().cpu())
    all_logits = torch.cat(logits)
    results = {"all_sources": metrics(all_logits, labels)}
    for source in sorted(set(source_names)):
        mask = torch.from_numpy(source_names == source)
        results[source] = metrics(all_logits[mask], labels[mask])
    return all_logits, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strength", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if not 0.0 <= args.strength <= 1.0:
        raise ValueError("--strength must be between 0 and 1.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(MANIFEST)
    source_manifest = pd.read_csv(SOURCE_MANIFEST)
    signer_rows = source_manifest.loc[
        source_manifest["dataset_id"].eq("VieSign-10K"),
        ["sample_id", "signer_id", "split"],
    ]
    joined = manifest.merge(
        signer_rows,
        on="sample_id",
        how="left",
        suffixes=("_model", "_source"),
        validate="one_to_one",
    )
    known = joined["signer_id"].notna()
    if (joined.loc[known, "split_model"] != joined.loc[known, "split_source"]).any():
        raise ValueError("Verified signer metadata disagrees with the model split.")
    train_mask = joined["split_model"].eq("train").to_numpy()
    val_mask = joined["split_model"].eq("val").to_numpy()
    test_mask = joined["split_model"].eq("test").to_numpy()
    signer_ids = sorted(joined.loc[known, "signer_id"].astype(int).unique().tolist())
    signer_to_index = {signer_id: index for index, signer_id in enumerate(signer_ids)}
    signer_targets = np.full(len(joined), -1, dtype=np.int64)
    for row_index, signer_id in enumerate(joined["signer_id"]):
        if pd.notna(signer_id):
            signer_targets[row_index] = signer_to_index[int(signer_id)]
    source_names = joined["sample_id"].str.split(":").str[0].to_numpy()

    known_train_signers = set(signer_targets[train_mask][signer_targets[train_mask] >= 0])
    known_val_signers = set(signer_targets[val_mask][signer_targets[val_mask] >= 0])
    known_test_signers = set(signer_targets[test_mask][signer_targets[test_mask] >= 0])
    if known_train_signers & known_val_signers or known_train_signers & known_test_signers:
        raise ValueError("Verified VieSign signers leak across train and held-out splits.")
    if not known_train_signers or not known_val_signers:
        raise ValueError("Verified signer labels are required in train and validation.")

    all_features = load_features(manifest)
    labels = torch.tensor(manifest["class_id"].astype(int).to_numpy(), dtype=torch.long)
    signer_targets_tensor = torch.from_numpy(signer_targets)
    x_train, y_train = all_features[train_mask], labels[train_mask]
    signer_train = signer_targets_tensor[train_mask]
    signer_known = signer_train >= 0
    train_data = TensorDataset(x_train, y_train, signer_train)
    loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )

    model = SignerAdversarialTCN(num_signers=len(signer_ids)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    class_counts = torch.bincount(y_train, minlength=420).float().clamp_min(1)
    class_prior = class_counts.log().to(device)
    signer_counts = torch.bincount(signer_train[signer_known], minlength=len(signer_ids)).float()
    signer_weights = signer_counts.sum() / (len(signer_ids) * signer_counts)
    signer_weights = signer_weights.to(device)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"pose_tcn_grl{args.strength:g}_seed{args.seed}"
    checkpoint_path = OUT_DIR / f"{stem}_best.pt"
    best_score = -1.0
    stale_epochs = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        signer_loss_sum = 0.0
        signer_count = 0
        for features, class_targets, domain_targets in loader:
            features = features.to(device, non_blocking=True)
            class_targets = class_targets.to(device, non_blocking=True)
            domain_targets = domain_targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            class_logits, signer_logits = model(features, args.strength)
            class_loss = F.cross_entropy(
                class_logits + class_prior[None, :],
                class_targets,
                label_smoothing=0.05,
            )
            has_signer = domain_targets >= 0
            if has_signer.any():
                domain_loss = F.cross_entropy(
                    signer_logits[has_signer],
                    domain_targets[has_signer],
                    weight=signer_weights,
                )
                signer_loss_sum += float(domain_loss.detach()) * int(has_signer.sum())
                signer_count += int(has_signer.sum())
                loss = class_loss + domain_loss
            else:
                loss = class_loss
            loss.backward()
            optimizer.step()
            loss_sum += float(class_loss.detach()) * len(class_targets)

        scheduler.step()
        val_logits, val_metrics = evaluate(
            model,
            all_features[val_mask],
            labels[val_mask],
            source_names[val_mask],
            device,
            args.batch_size,
            args.strength,
        )
        score = 0.5 * val_metrics["all_sources"]["top1"] + 0.5 * val_metrics["all_sources"]["macro_f1"]
        record = {
            "epoch": epoch,
            "train_class_loss": round(loss_sum / len(y_train), 6),
            "train_signer_loss": round(signer_loss_sum / max(1, signer_count), 6),
            "validation": val_metrics,
            "validation_score": round(score, 6),
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

        if score > best_score:
            best_score = score
            stale_epochs = 0
            torch.save(
                {
                    "architecture": "Pose TCN with verified-signer gradient reversal",
                    "seed": args.seed,
                    "strength": args.strength,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "validation": val_metrics,
                    "validation_score": score,
                    "signer_ids": signer_ids,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    best = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    reference = torch.load(REFERENCE_CHECKPOINT, map_location="cpu", weights_only=False)
    reference_model = PoseTemporalTCN(num_classes=420).to(device)
    reference_model.load_state_dict(reference["model_state_dict"])
    reference_model.eval()
    reference_logits = []
    with torch.inference_mode():
        for start in range(0, int(val_mask.sum()), args.batch_size):
            batch = all_features[val_mask][start : start + args.batch_size].to(device)
            reference_logits.append(reference_model(batch).float().cpu())
    reference_logits = torch.cat(reference_logits)
    reference_val = {"all_sources": metrics(reference_logits, labels[val_mask])}
    for source in sorted(set(source_names[val_mask])):
        source_mask = torch.from_numpy(source_names[val_mask] == source)
        reference_val[source] = metrics(reference_logits[source_mask], labels[val_mask][source_mask])

    test_metrics = None
    if args.test:
        model.load_state_dict(best["model_state_dict"])
        _, test_metrics = evaluate(
            model,
            all_features[test_mask],
            labels[test_mask],
            source_names[test_mask],
            device,
            args.batch_size,
            args.strength,
        )

    result = {
        "architecture": "Uniform 32-frame Pose TCN + gradient-reversal signer head",
        "protocol": {
            "selection": "all-source validation score = mean(Top-1, Macro-F1)",
            "test_used_for_selection": False,
            "signer_labels": "VieSign-10K only; unmatched sources omitted from signer loss",
            "signer_overlap": {
                "train_validation": len(known_train_signers & known_val_signers),
                "train_test": len(known_train_signers & known_test_signers),
            },
        },
        "data": {
            "train": int(train_mask.sum()),
            "validation": int(val_mask.sum()),
            "test": int(test_mask.sum()),
            "known_signer_train": int((signer_targets[train_mask] >= 0).sum()),
            "known_signer_validation": int((signer_targets[val_mask] >= 0).sum()),
            "known_signer_test": int((signer_targets[test_mask] >= 0).sum()),
            "signers": len(signer_ids),
            "signer_train_rows_by_source": {
                str(source): int(count)
                for source, count in pd.Series(source_names[train_mask][signer_targets[train_mask] >= 0]).value_counts().items()
            },
            "classes": int(manifest["class_id"].nunique()),
        },
        "training": {
            "seed": args.seed,
            "gradient_reversal_strength": args.strength,
            "epochs_completed": len(history),
            "train_seconds": round(time.perf_counter() - started, 2),
            "batch_size": args.batch_size,
            "test_evaluated": args.test,
        },
        "validation": best["validation"],
        "reference_v4_seed123_validation": reference_val,
        "validation_score": round(best_score, 6),
        "test": test_metrics,
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256(checkpoint_path),
        "history": history,
    }
    report_path = REPORT_DIR / f"{stem}.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
