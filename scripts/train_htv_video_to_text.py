#!/usr/bin/env python3
"""Train and evaluate an experimental HTV interpreter-video-to-Vietnamese model."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
import transformers
from transformers import MT5ForConditionalGeneration, MT5Tokenizer
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results" / "htv_slt" / "source_disjoint_manifest.csv"
RGB_CHECKPOINT = ROOT / "checkpoints_combined_resnet50" / "sign_model_best.pt"
MT5_CACHE = (
    Path.home() / ".cache/huggingface/hub/models--google--mt5-small/snapshots/"
    "73fb5dbe4756edadc8fbe8c769b0a109493acf7a"
)
FRAME_COUNT = 16
FRAME_SIZE = 224
MAX_TARGET_TOKENS = 128
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class HTVClips(Dataset):
    def __init__(self, rows: list[dict[str, str]], tokenizer: MT5Tokenizer):
        self.rows = rows
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.rows[index]
        cap = cv2.VideoCapture(row["video_path"])
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source video for sample {row['sample_id']}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            cap.release()
            raise RuntimeError(f"Invalid source-video FPS for sample {row['sample_id']}")

        start, end = float(row["start"]), float(row["end"])
        positions = np.linspace(start + (end - start) * 0.04, end - (end - start) * 0.04, FRAME_COUNT)
        frames: list[np.ndarray] = []
        for seconds in positions:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(seconds * 1000))
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                raise RuntimeError(f"Cannot decode sample {row['sample_id']} at {seconds:.3f}s")
            height, width = frame.shape[:2]
            crop = frame[int(height * 0.60):, :max(1, int(width * 0.25))]
            if crop.size == 0:
                cap.release()
                raise RuntimeError(f"Empty interpreter ROI for sample {row['sample_id']}")
            resized = cv2.resize(crop, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        cap.release()

        pixels = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0
        pixels = (pixels - MEAN) / STD
        target_ids = self.tokenizer.encode(
            row["text"], add_special_tokens=False
        )[:MAX_TARGET_TOKENS - 1]
        target_ids.append(1)
        return pixels, torch.tensor(target_ids, dtype=torch.long), row["sample_id"]


def collate_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor, str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    frames, targets, sample_ids = zip(*batch)
    target_length = max(len(ids) for ids in targets)
    padded = torch.zeros((len(targets), target_length), dtype=torch.long)
    for index, ids in enumerate(targets):
        padded[index, :len(ids)] = ids
    return torch.stack(frames), padded, padded.ne(0), list(sample_ids)


def load_backbone(checkpoint_path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    spatial_state = {
        key.removeprefix("spatial_backbone."): value
        for key, value in state.items()
        if key.startswith("spatial_backbone.")
    }
    if not spatial_state:
        raise ValueError(f"No spatial_backbone weights in {checkpoint_path}")
    resnet = models.resnet50(weights=None)
    backbone = nn.Sequential(*list(resnet.children())[:-1])
    backbone.load_state_dict(spatial_state, strict=True)
    backbone = backbone.to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    return backbone


@torch.no_grad()
def cache_features(
    rows: list[dict[str, str]],
    tokenizer: MT5Tokenizer,
    backbone: nn.Module,
    device: torch.device,
    batch_size: int,
    workers: int,
) -> tuple[torch.Tensor, list[torch.Tensor], list[str]]:
    loader = DataLoader(
        HTVClips(rows, tokenizer), batch_size=batch_size, shuffle=False,
        num_workers=workers, collate_fn=collate_batch, pin_memory=True,
    )
    features: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    sample_ids: list[str] = []
    for batch_index, (frames, labels, _, ids) in enumerate(loader, 1):
        batch, times = frames.shape[:2]
        flat = frames.flatten(0, 1).to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            embeddings = backbone(flat).flatten(1)
        features.append(embeddings.reshape(batch, times, -1).half().cpu())
        targets.extend(labels)
        sample_ids.extend(ids)
        if batch_index % 100 == 0 or batch_index == len(loader):
            print(f"  feature batches {batch_index}/{len(loader)}", flush=True)
    return torch.cat(features), targets, sample_ids


class VisualMT5(nn.Module):
    def __init__(self, pretrained: MT5ForConditionalGeneration):
        super().__init__()
        self.project = nn.Linear(2048, pretrained.config.d_model)
        self.model = pretrained

    def encode(self, features: torch.Tensor) -> tuple[BaseModelOutput, torch.Tensor]:
        mask = torch.ones(features.shape[:2], dtype=torch.long, device=features.device)
        visual = self.project(features.float())
        return BaseModelOutput(last_hidden_state=visual), mask

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        encoded, mask = self.encode(features)
        labels = labels.masked_fill(labels.eq(0), -100)
        return self.model(
            encoder_outputs=encoded,
            attention_mask=mask,
            labels=labels,
            use_cache=False,
        ).loss

    @torch.no_grad()
    def generate(self, features: torch.Tensor) -> torch.Tensor:
        encoded, mask = self.encode(features)
        return self.model.generate(
            encoder_outputs=encoded,
            attention_mask=mask,
            max_new_tokens=MAX_TARGET_TOKENS,
            num_beams=2,
            use_cache=True,
        )


def pad_targets(targets: list[torch.Tensor]) -> torch.Tensor:
    width = max(len(target) for target in targets)
    padded = torch.zeros((len(targets), width), dtype=torch.long)
    for index, target in enumerate(targets):
        padded[index, :len(target)] = target
    return padded


def word_error_rate(reference: str, hypothesis: str) -> float:
    reference_words = re.findall(r"\w+", reference.lower(), flags=re.UNICODE)
    hypothesis_words = re.findall(r"\w+", hypothesis.lower(), flags=re.UNICODE)
    if not reference_words:
        return float(bool(hypothesis_words))
    previous = list(range(len(hypothesis_words) + 1))
    for i, ref_word in enumerate(reference_words, 1):
        current = [i]
        for j, hyp_word in enumerate(hypothesis_words, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ref_word != hyp_word),
            ))
        previous = current
    return previous[-1] / len(reference_words)


def score_predictions(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    if not references:
        raise ValueError("Cannot score an empty evaluation split")
    return {
        "sample_count": len(references),
        "word_error_rate": float(np.mean([
            word_error_rate(reference, hypothesis)
            for reference, hypothesis in zip(references, hypotheses)
        ])),
        "exact_match": float(np.mean([
            re.sub(r"\W+", "", ref.lower()) == re.sub(r"\W+", "", hyp.lower())
            for ref, hyp in zip(references, hypotheses)
        ])),
    }


def decode_generated(sequence: list[int], tokenizer: MT5Tokenizer) -> str:
    text_ids = []
    for token_id in sequence:
        token_id = int(token_id)
        if token_id < 0 or token_id >= len(tokenizer) or token_id in tokenizer.all_special_ids:
            continue
        token = tokenizer.convert_ids_to_tokens(token_id)
        if token and token.startswith("▁<extra_id_"):
            continue
        text_ids.append(token_id)
    return tokenizer.decode(text_ids, skip_special_tokens=True)


@torch.no_grad()
def evaluate(
    model: VisualMT5,
    features: torch.Tensor,
    references: list[str],
    tokenizer: MT5Tokenizer,
    device: torch.device,
    batch_size: int = 1,
) -> tuple[dict[str, float], list[str]]:
    model.eval()
    hypotheses: list[str] = []
    for start in range(0, len(features), batch_size):
        batch = features[start:start + batch_size].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            generated = model.generate(batch)
        for sequence in generated:
            hypotheses.append(decode_generated(sequence.tolist(), tokenizer))
    return score_predictions(references, hypotheses), hypotheses


def take_limit(rows: list[dict[str, str]], limit: int, seed: int) -> list[dict[str, str]]:
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows if limit <= 0 else rows[:limit]


def cache_split(
    split: str,
    rows: list[dict[str, str]],
    tokenizer: MT5Tokenizer,
    backbone: nn.Module,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str]]:
    print(f"Extracting {split} visual features from {len(rows)} clips", flush=True)
    features, targets, sample_ids = cache_features(
        rows, tokenizer, backbone, device, args.frame_batch_size, args.workers
    )
    return features, pad_targets(targets), sample_ids, [row["text"] for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--rgb-checkpoint", type=Path, default=RGB_CHECKPOINT)
    parser.add_argument("--mt5-cache", type=Path, default=MT5_CACHE)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "htv_slt")
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--train-limit", type=int, default=4000,
                        help="Maximum training clips; 0 uses all available training rows.")
    parser.add_argument("--validation-limit", type=int, default=256)
    parser.add_argument("--test-limit", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--frame-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this bounded mT5 training run.")
    model_weights = (args.mt5_cache / "model.safetensors", args.mt5_cache / "pytorch_model.bin")
    for required in (args.manifest, args.rgb_checkpoint, args.mt5_cache / "spiece.model",
                     args.mt5_cache / "config.json"):
        if not required.is_file():
            raise FileNotFoundError(f"Required local asset is missing: {required}")
    if not any(path.is_file() for path in model_weights):
        raise FileNotFoundError(f"No mT5 model weights found in {args.mt5_cache}")
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation < 1:
        raise ValueError("epochs, batch-size, and gradient-accumulation must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with args.manifest.open(encoding="utf-8", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    split_rows = {
        name: take_limit(
            [row for row in manifest_rows if row["split"] == name],
            limit, args.seed + offset,
        )
        for name, limit, offset in (
            ("train", args.train_limit, 1),
            ("validation", args.validation_limit, 2),
            ("test", args.test_limit, 3),
        )
    }
    if any(not split_rows[name] for name in ("train", "validation", "test")):
        raise ValueError("Manifest must contain non-empty train, validation, and test splits")
    group_sets = {
        name: {row["video_id"] for row in rows}
        for name, rows in split_rows.items()
    }
    if (group_sets["train"] & group_sets["validation"]
            or group_sets["train"] & group_sets["test"]
            or group_sets["validation"] & group_sets["test"]):
        raise ValueError("Source-video leakage found across selected splits")

    tokenizer = MT5Tokenizer.from_pretrained(args.mt5_cache, local_files_only=True)
    backbone = load_backbone(args.rgb_checkpoint, device)
    cached = {
        name: cache_split(name, rows, tokenizer, backbone, device, args)
        for name, rows in split_rows.items()
    }
    del backbone
    torch.cuda.empty_cache()

    pretrained = MT5ForConditionalGeneration.from_pretrained(
        args.mt5_cache, torch_dtype=torch.float32, local_files_only=True
    )
    pretrained.config.use_cache = False
    model = VisualMT5(pretrained).to(device)
    if args.resume_checkpoint:
        resume = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(resume["model_state_dict"], strict=True)
    optimizer = torch.optim.AdamW([
        {"params": model.project.parameters(), "lr": 1e-4},
        {"params": model.model.parameters(), "lr": 2e-5},
    ], weight_decay=0.01)
    best_val_loss = float("inf")
    checkpoint_path = args.output_dir / "htv_video_to_text.pt"

    train_features, train_targets, _, _ = cached["train"]
    train_loader = DataLoader(
        torch.utils.data.TensorDataset(train_features, train_targets),
        batch_size=args.batch_size, shuffle=True,
    )
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps = 0
        for step, (features, targets) in enumerate(train_loader, 1):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(features.to(device), targets.to(device))
                scaled_loss = loss / args.gradient_accumulation
            scaled_loss.backward()
            if step % args.gradient_accumulation == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            running_loss += float(loss.detach())
            steps += 1
            if step % 50 == 0 or step == len(train_loader):
                print(f"epoch {epoch + 1}/{args.epochs} step {step}/{len(train_loader)} "
                      f"loss={running_loss / steps:.4f}", flush=True)
        val_features, val_targets, _, _ = cached["validation"]
        model.eval()
        val_loss_total = 0.0
        val_batches = 0
        with torch.no_grad():
            for features, targets in DataLoader(
                torch.utils.data.TensorDataset(val_features, val_targets),
                batch_size=args.batch_size,
            ):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    val_loss_total += float(model(features.to(device), targets.to(device)))
                val_batches += 1
        val_loss = val_loss_total / max(1, val_batches)
        print(f"epoch {epoch + 1} validation_loss={val_loss:.4f}", flush=True)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "validation_loss": best_val_loss,
                "epoch": epoch + 1,
                "seed": args.seed,
                "frame_count": FRAME_COUNT,
                "frame_size": FRAME_SIZE,
                "max_target_tokens": MAX_TARGET_TOKENS,
                "split_policy": "sha256(video_id) mod 100: 80/10/10",
            }, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    results: dict[str, Any] = {
        "model": "frozen VSL ResNet-50 spatial backbone + trainable mT5-small visual encoder/decoder",
        "dataset": "ViSL-News HTV interpreter crop; source-video-disjoint deterministic 80/10/10 split",
        "limitations": [
            "Training uses the first seeded subset when a split limit is set.",
            "Sentence transcripts are ASR-derived and need not exactly match the interpreter's signing.",
            "All five signers occur across splits; this evaluates unseen source videos, not unseen signers.",
            "This is an experimental sentence translator, not a real-time webcam recognizer.",
        ],
        "environment": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "seed": args.seed,
        },
        "split_sizes": {name: len(rows) for name, rows in split_rows.items()},
        "best_epoch": checkpoint["epoch"],
        "best_validation_loss": checkpoint["validation_loss"],
        "checkpoint": str(checkpoint_path.resolve()),
    }
    prediction_path = args.output_dir / "test_predictions.csv"
    test_features, _, test_ids, test_references = cached["test"]
    metrics, hypotheses = evaluate(model, test_features, test_references, tokenizer, device)
    results["test_metrics"] = metrics
    with prediction_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "reference", "prediction"])
        writer.writeheader()
        writer.writerows(
            {"sample_id": sample_id, "reference": reference, "prediction": hypothesis}
            for sample_id, reference, hypothesis in zip(test_ids, test_references, hypotheses)
        )
    results["predictions"] = str(prediction_path.resolve())
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
