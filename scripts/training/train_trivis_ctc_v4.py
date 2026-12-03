#!/usr/bin/env python3
"""Train and evaluate a transcript-disjoint TriViS pose-to-gloss CTC recognizer."""

import argparse
from functools import partial
import hashlib
import io
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from scripts.training.train_trivis_ctc_direct import CTCModel

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "adapters/trivis_sequence/v4/trivis_text_sign_v4_manifest.csv"
CACHE_DIR = ROOT / "data/processed/trivis_ctc_shards"
OUT_DIR = ROOT / "research_checkpoints/trivis_ctc_v4"
REPORT_DIR = ROOT / "research_reports/trivis_ctc_v4"
TARGET_FRAMES = 48
FEATURE_DIM = 225


class DilatedResidualBlock(torch.nn.Module):
    def __init__(self, channels, dilation, dropout=0.1):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Conv1d(
                channels, channels, kernel_size=3, padding=dilation, dilation=dilation
            ),
            torch.nn.BatchNorm1d(channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Conv1d(
                channels, channels, kernel_size=3, padding=dilation, dilation=dilation
            ),
            torch.nn.BatchNorm1d(channels),
        )
        self.activation = torch.nn.GELU()

    def forward(self, inputs):
        return self.activation(inputs + self.layers(inputs))


class DilatedCTCModel(torch.nn.Module):
    def __init__(self, num_tokens):
        super().__init__()
        self.project = torch.nn.Sequential(
            torch.nn.Linear(FEATURE_DIM, 256),
            torch.nn.LayerNorm(256),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
        )
        self.temporal = torch.nn.Sequential(
            DilatedResidualBlock(256, dilation=1),
            DilatedResidualBlock(256, dilation=2),
            DilatedResidualBlock(256, dilation=4),
        )
        self.head = torch.nn.Linear(256, num_tokens)

    def forward(self, features):
        hidden = self.project(features).transpose(1, 2)
        hidden = self.temporal(hidden).transpose(1, 2)
        return self.head(hidden)


class NvidiaSmiSampler:
    def __init__(self, interval_seconds=2.0):
        if shutil.which("nvidia-smi") is None:
            raise FileNotFoundError("nvidia-smi is required to record GPU utilization.")
        self.interval_seconds = interval_seconds
        self.samples = []
        self.error = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                output = subprocess.run(
                    [
                        "nvidia-smi",
                        "--id=0",
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=5,
                ).stdout.strip()
                utilization, memory_used = output.split(",", maxsplit=1)
                self.samples.append(
                    {
                        "gpu_utilization_percent": float(utilization.strip()),
                        "gpu_memory_used_mib": float(memory_used.strip()),
                    }
                )
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                self.error = error
                self.stop_event.set()
                return
            self.stop_event.wait(self.interval_seconds)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        if self.error is not None:
            raise RuntimeError("Failed to collect GPU utilization telemetry.") from self.error

    def summary(self, start_index=0):
        samples = self.samples[start_index:]
        if not samples:
            raise RuntimeError("No GPU utilization samples were collected.")
        return {
            "gpu_utilization_percent_mean": round(
                float(np.mean([sample["gpu_utilization_percent"] for sample in samples])),
                2,
            ),
            "gpu_utilization_percent_max": max(
                sample["gpu_utilization_percent"] for sample in samples
            ),
            "gpu_memory_used_mib_max": max(
                sample["gpu_memory_used_mib"] for sample in samples
            ),
            "gpu_telemetry_samples": len(samples),
        }


class CTCSequenceDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.from_numpy(features)
        self.targets = targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.features[index], self.targets[index]


def collate_sequences(rows, target_frames=TARGET_FRAMES):
    features, targets = zip(*rows)
    target_lengths = torch.tensor([len(target) for target in targets], dtype=torch.long)
    flattened_targets = torch.tensor(
        [token for target in targets for token in target], dtype=torch.long
    )
    input_lengths = torch.full((len(rows),), target_frames, dtype=torch.long)
    return torch.stack(features), flattened_targets, input_lengths, target_lengths


def minimum_ctc_frames(target):
    repeated = sum(left == right for left, right in zip(target, target[1:]))
    return len(target) + repeated


def update_validation_progress(
    metric, best_checkpoint_metric, best_patience_metric, stale_epochs, min_delta
):
    checkpoint_improved = metric < best_checkpoint_metric
    if checkpoint_improved:
        best_checkpoint_metric = metric
    if metric < best_patience_metric - min_delta:
        best_patience_metric = metric
        stale_epochs = 0
    else:
        stale_epochs += 1
    return (
        best_checkpoint_metric,
        best_patience_metric,
        stale_epochs,
        checkpoint_improved,
    )


def levenshtein(prediction, reference):
    previous = list(range(len(reference) + 1))
    for i, predicted_token in enumerate(prediction, 1):
        current = [i]
        for j, reference_token in enumerate(reference, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (predicted_token != reference_token),
                )
            )
        previous = current
    return previous[-1]


def decode_greedy(logits):
    predictions = logits.argmax(dim=-1).cpu().numpy()
    decoded = []
    for row in predictions:
        sequence = []
        previous = -1
        for token in row:
            token = int(token)
            if token != previous and token != 0:
                sequence.append(token)
            previous = token
        decoded.append(sequence)
    return decoded


def decode_character_sequence(sequence, token_names):
    separator_id = token_names.index("<sep>")
    glosses = []
    current = []
    for token_id in sequence:
        if token_id == separator_id:
            if current:
                glosses.append("".join(current))
                current = []
        else:
            current.append(token_names[token_id])
    if current:
        glosses.append("".join(current))
    return glosses


def train_subword_tokenizer(training_glosses, vocab_size):
    import sentencepiece as sentencepiece

    model_writer = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(training_glosses),
        model_writer=model_writer,
        model_type="bpe",
        vocab_size=vocab_size,
        character_coverage=1.0,
        byte_fallback=True,
        hard_vocab_limit=False,
        unk_id=0,
        bos_id=-1,
        eos_id=-1,
        num_threads=1,
        shuffle_input_sentence=False,
        minloglevel=2,
    )
    model_proto = model_writer.getvalue()
    processor = sentencepiece.SentencePieceProcessor(model_proto=model_proto)
    return processor, model_proto


def decode_subword_sequence(sequence, token_names, processor):
    separator_id = token_names.index("<sep>")
    glosses = []
    current = []
    for token_id in sequence:
        if token_id == separator_id:
            if current:
                glosses.append(processor.decode(current))
                current = []
        else:
            current.append(token_names[token_id])
    if current:
        glosses.append(processor.decode(current))
    return glosses


def encode_target_sequence(glosses, token_to_id, target_unit, processor=None):
    if target_unit == "character":
        target = []
        for index, gloss in enumerate(glosses):
            if index:
                target.append(token_to_id["<sep>"])
            for character in gloss:
                token_id = token_to_id.get(character)
                if token_id is None:
                    return None
                target.append(token_id)
        return target
    if target_unit == "subword":
        if processor is None:
            raise ValueError("A SentencePiece processor is required for subword targets.")
        target = []
        for index, gloss in enumerate(glosses):
            if index:
                target.append(token_to_id["<sep>"])
            for piece in processor.encode(gloss, out_type=str):
                token_id = token_to_id.get(piece)
                if token_id is None:
                    return None
                target.append(token_id)
        return target
    if any(gloss not in token_to_id for gloss in glosses):
        return None
    return [token_to_id[gloss] for gloss in glosses]


def sequence_metrics(
    model,
    loader,
    references,
    token_names,
    device,
    target_unit="gloss",
    processor=None,
):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for features, _, _, _ in loader:
            logits = model(features.to(device))
            predictions.extend(decode_greedy(logits))
    if len(predictions) != len(references):
        raise ValueError("Prediction/reference count mismatch.")
    if target_unit == "character":
        predictions_for_metrics = [
            decode_character_sequence(prediction, token_names)
            for prediction in predictions
        ]
        references_for_metrics = [
            decode_character_sequence(reference, token_names)
            for reference in references
        ]
    elif target_unit == "subword":
        predictions_for_metrics = [
            decode_subword_sequence(prediction, token_names, processor)
            for prediction in predictions
        ]
        references_for_metrics = [
            decode_subword_sequence(reference, token_names, processor)
            for reference in references
        ]
    else:
        predictions_for_metrics = predictions
        references_for_metrics = references
    distance = sum(
        levenshtein(prediction, target)
        for prediction, target in zip(predictions_for_metrics, references_for_metrics)
    )
    reference_tokens = sum(len(target) for target in references_for_metrics)
    exact = sum(
        prediction == target
        for prediction, target in zip(predictions_for_metrics, references_for_metrics)
    )
    decoded_examples = []
    for index, (prediction, target) in enumerate(zip(predictions, references)):
        if index == 5:
            break
        if target_unit == "gloss":
            predicted_glosses = [token_names[token] for token in prediction]
            reference_glosses = [token_names[token] for token in target]
        else:
            predicted_glosses = predictions_for_metrics[index]
            reference_glosses = references_for_metrics[index]
        decoded_examples.append(
            {"reference": reference_glosses, "prediction": predicted_glosses}
        )
    return {
        "samples": len(references),
        "gloss_error_rate": round(distance / max(1, reference_tokens), 6),
        "exact_sequence_accuracy": round(exact / max(1, len(references)), 6),
        "reference_gloss_tokens": reference_tokens,
        "decoded_examples": decoded_examples,
    }


def load_cached_sequences(
    manifest,
    split_names,
    token_to_id,
    target_unit="gloss",
    processor=None,
    target_frames=TARGET_FRAMES,
    cache_dir=CACHE_DIR,
):
    metadata = manifest.set_index("key")
    feature_parts = {split: [] for split in split_names}
    encoded_targets = {split: [] for split in split_names}
    stats = {
        split: {"rows": 0, "oov_rows": 0, "ctc_infeasible_rows": 0}
        for split in split_names
    }
    shard_files = sorted(cache_dir.glob("shard_*.npz"))
    if not shard_files:
        raise FileNotFoundError(f"No sharded cache found in {cache_dir}")
    cached_keys = set()

    for shard_path in shard_files:
        with np.load(shard_path, allow_pickle=False) as shard:
            features = shard["features"]
            keys = shard["keys"]
            for feature, key in zip(features, keys):
                if feature.shape != (target_frames, FEATURE_DIM):
                    raise ValueError(
                        f"Unexpected feature shape in {shard_path}: {feature.shape}; "
                        f"expected {(target_frames, FEATURE_DIM)}."
                    )
                key = str(key)
                if key not in metadata.index:
                    continue
                if key in cached_keys:
                    raise ValueError(f"Duplicate cache key: {key}")
                cached_keys.add(key)
                row = metadata.loc[key]
                split = str(row["split_v4"])
                if split not in split_names:
                    continue
                stats[split]["rows"] += 1
                glosses = [
                    gloss.strip()
                    for gloss in str(row["normalized_gloss_sequence"]).split(" | ")
                    if gloss.strip()
                ]
                target = encode_target_sequence(
                    glosses, token_to_id, target_unit, processor
                )
                if target is None:
                    stats[split]["oov_rows"] += 1
                    continue
                if minimum_ctc_frames(target) > target_frames:
                    stats[split]["ctc_infeasible_rows"] += 1
                    continue
                feature_parts[split].append(feature)
                encoded_targets[split].append(target)
        print(
            json.dumps(
                {
                    "cache_shard": shard_path.name,
                    "cached_keys_seen": len(cached_keys),
                }
            ),
            flush=True,
        )

    expected_keys = set(manifest["key"])
    missing_keys = expected_keys - cached_keys
    if missing_keys:
        raise ValueError(
            f"Feature cache is missing {len(missing_keys)} manifest keys; "
            f"first missing key: {sorted(missing_keys)[0]}"
        )

    features_by_split = {
        split: np.stack(parts).astype(np.float32, copy=False)
        for split, parts in feature_parts.items()
    }
    for split in split_names:
        accepted = len(encoded_targets[split])
        stats[split]["accepted_rows"] = accepted
        stats[split]["coverage"] = round(
            accepted / max(1, stats[split]["rows"]), 6
        )
    return features_by_split, encoded_targets, stats


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--tag", default="baseline")
    parser.add_argument(
        "--architecture",
        choices=("baseline", "dilated_tcn_v1"),
        default="baseline",
    )
    parser.add_argument(
        "--target-unit",
        choices=("gloss", "character", "subword"),
        default="gloss",
    )
    parser.add_argument("--subword-vocab-size", type=int, default=512)
    parser.add_argument("--target-frames", type=int, default=TARGET_FRAMES)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--eval-only-checkpoint", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if args.target_frames < 1:
        raise ValueError("--target-frames must be positive.")
    if args.target_unit == "subword" and args.subword_vocab_size < 300:
        raise ValueError("--subword-vocab-size must be at least 300 for byte fallback.")
    cache_dir = args.cache_dir if args.cache_dir.is_absolute() else ROOT / args.cache_dir
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaded_checkpoint = None
    architecture = args.architecture
    if args.eval_only_checkpoint:
        loaded_checkpoint = torch.load(
            args.eval_only_checkpoint, map_location="cpu", weights_only=False
        )
        architecture = loaded_checkpoint.get("model_type", "baseline")
        if args.target_unit != loaded_checkpoint.get("target_unit", "gloss"):
            raise ValueError("Checkpoint target unit does not match --target-unit.")
        if loaded_checkpoint.get("target_frames", TARGET_FRAMES) != args.target_frames:
            raise ValueError("Checkpoint frame count does not match --target-frames.")

    manifest = pd.read_csv(MANIFEST)
    if manifest["key"].duplicated().any():
        raise ValueError("Transcript-disjoint manifest contains duplicate recording keys.")
    transcript_splits = manifest.groupby("normalized_transcript_v4")["split_v4"].nunique()
    if (transcript_splits > 1).any():
        raise ValueError("Transcript leakage detected in the v4 manifest.")
    train_glosses = sorted(
        {
            gloss.strip()
            for sequence in manifest.loc[
                manifest["split_v4"].eq("train"), "normalized_gloss_sequence"
            ].astype(str)
            for gloss in sequence.split(" | ")
            if gloss.strip()
        }
    )
    tokenizer_started = time.perf_counter()
    subword_processor = None
    subword_model_proto = None
    if args.target_unit == "character":
        train_characters = sorted(
            {character for gloss in train_glosses for character in gloss}
        )
        token_names = ["<blank>"] + train_characters + ["<sep>"]
    elif args.target_unit == "subword":
        if loaded_checkpoint is None:
            training_glosses = [
                gloss.strip()
                for sequence in manifest.loc[
                    manifest["split_v4"].eq("train"), "normalized_gloss_sequence"
                ].astype(str)
                for gloss in sequence.split(" | ")
                if gloss.strip()
            ]
            subword_processor, subword_model_proto = train_subword_tokenizer(
                training_glosses, args.subword_vocab_size
            )
        else:
            subword_model_proto = loaded_checkpoint.get("subword_model_proto")
            if subword_model_proto is None:
                raise ValueError("Subword checkpoint is missing its tokenizer model.")
            import sentencepiece as sentencepiece

            subword_processor = sentencepiece.SentencePieceProcessor(
                model_proto=subword_model_proto
            )
        subword_pieces = [
            subword_processor.id_to_piece(index)
            for index in range(subword_processor.get_piece_size())
        ]
        token_names = ["<blank>"] + subword_pieces + ["<sep>"]
    else:
        token_names = ["<blank>"] + train_glosses
    if args.target_unit == "subword":
        token_to_id = {
            piece: index + 1 for index, piece in enumerate(subword_pieces)
        }
        token_to_id["<sep>"] = len(token_names) - 1
    else:
        token_to_id = {gloss: index for index, gloss in enumerate(token_names)}
    tokenizer_seconds = time.perf_counter() - tokenizer_started
    splits = ("train", "validation", "test")
    features_by_split, targets_by_split, cache_stats = load_cached_sequences(
        manifest,
        splits,
        token_to_id,
        args.target_unit,
        processor=subword_processor,
        target_frames=args.target_frames,
        cache_dir=cache_dir,
    )
    if not targets_by_split["train"] or not targets_by_split["validation"]:
        raise ValueError("No feasible in-vocabulary train or validation rows.")

    train_dataset = CTCSequenceDataset(
        features_by_split["train"], targets_by_split["train"]
    )
    val_dataset = CTCSequenceDataset(
        features_by_split["validation"], targets_by_split["validation"]
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=partial(collate_sequences, target_frames=args.target_frames),
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=partial(collate_sequences, target_frames=args.target_frames),
        pin_memory=device.type == "cuda",
    )
    if architecture not in ("baseline", "dilated_tcn_v1"):
        raise ValueError(f"Unsupported checkpoint architecture: {architecture}")
    model_class = DilatedCTCModel if architecture == "dilated_tcn_v1" else CTCModel
    model = model_class(len(token_names)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"trivis_ctc_transcript_disjoint_{args.tag}_seed{args.seed}"
    checkpoint_path = OUT_DIR / f"{stem}_best.pt"
    tokenizer_path = None
    if subword_model_proto is not None and not args.eval_only_checkpoint:
        tokenizer_path = OUT_DIR / f"{stem}_sentencepiece.model"
        tokenizer_path.write_bytes(subword_model_proto)
    best_val_ger = float("inf")
    best_checkpoint_ger = float("inf")
    stale_epochs = 0
    history = []
    started = time.perf_counter()
    gpu_sampler = (
        NvidiaSmiSampler()
        if device.type == "cuda" and not args.eval_only_checkpoint
        else None
    )
    if gpu_sampler is not None:
        gpu_sampler.start()
    gpu_peak_memory_mib = 0.0

    if args.eval_only_checkpoint:
        checkpoint_path = args.eval_only_checkpoint.resolve()
        best = loaded_checkpoint
        if best["token_names"] != token_names:
            raise ValueError("Checkpoint vocabulary does not match the v4 training split.")
        model.load_state_dict(best["model_state_dict"])
    else:
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            train_started = epoch_started
            gpu_sample_start = len(gpu_sampler.samples) if gpu_sampler is not None else 0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model.train()
            loss_sum = 0.0
            sample_count = 0
            for features, targets, input_lengths, target_lengths in train_loader:
                features = features.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                input_lengths = input_lengths.to(device, non_blocking=True)
                target_lengths = target_lengths.to(device, non_blocking=True)
                logits = model(features).float()
                log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
                loss = F.ctc_loss(
                    log_probs,
                    targets,
                    input_lengths,
                    target_lengths,
                    blank=0,
                    zero_infinity=False,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite CTC loss at epoch {epoch}.")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_sum += float(loss.detach()) * len(features)
                sample_count += len(features)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_seconds = time.perf_counter() - train_started
            scheduler.step()

            validation_started = time.perf_counter()
            validation = sequence_metrics(
                model,
                val_loader,
                targets_by_split["validation"],
                token_names,
                device,
                args.target_unit,
                subword_processor,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                gpu_peak_memory_mib = max(
                    gpu_peak_memory_mib,
                    torch.cuda.max_memory_allocated(device) / (1024**2),
                )
            validation_seconds = time.perf_counter() - validation_started
            record = {
                "epoch": epoch,
                "train_loss": round(loss_sum / sample_count, 6),
                "validation": {
                    key: value
                    for key, value in validation.items()
                    if key != "decoded_examples"
                },
                "train_seconds": round(train_seconds, 2),
                "validation_seconds": round(validation_seconds, 2),
                "epoch_seconds": round(time.perf_counter() - epoch_started, 2),
                "train_samples_per_second": round(sample_count / train_seconds, 2),
                "peak_cuda_memory_allocated_mib": round(
                    torch.cuda.max_memory_allocated(device) / (1024**2), 2
                )
                if device.type == "cuda"
                else None,
                "peak_cuda_memory_reserved_mib": round(
                    torch.cuda.max_memory_reserved(device) / (1024**2), 2
                )
                if device.type == "cuda"
                else None,
                "gpu_telemetry": gpu_sampler.summary(gpu_sample_start)
                if gpu_sampler is not None
                else None,
            }
            history.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            (
                best_checkpoint_ger,
                best_val_ger,
                stale_epochs,
                checkpoint_improved,
            ) = update_validation_progress(
                validation["gloss_error_rate"],
                best_checkpoint_ger,
                best_val_ger,
                stale_epochs,
                args.min_delta,
            )
            if checkpoint_improved:
                checkpoint = {
                    "architecture": (
                        f"{args.target_frames}-frame dilated residual temporal CTC"
                        if architecture == "dilated_tcn_v1"
                        else f"{args.target_frames}-frame pose TCN CTC"
                    ),
                    "model_type": architecture,
                    "target_unit": args.target_unit,
                    "seed": args.seed,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "token_names": token_names,
                    "target_frames": args.target_frames,
                    "feature_dim": FEATURE_DIM,
                    "validation": validation,
                    "subword_model_proto": subword_model_proto,
                }
                torch.save(checkpoint, checkpoint_path)
            if stale_epochs >= args.patience:
                break

        best = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if gpu_sampler is not None:
            gpu_sampler.stop()
    model.load_state_dict(best["model_state_dict"])
    test_metrics = None
    if args.test or args.eval_only_checkpoint:
        test_dataset = CTCSequenceDataset(
            features_by_split["test"], targets_by_split["test"]
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=partial(collate_sequences, target_frames=args.target_frames),
            pin_memory=device.type == "cuda",
        )
        test_metrics = sequence_metrics(
            model,
            test_loader,
            targets_by_split["test"],
            token_names,
            device,
            args.target_unit,
            subword_processor,
        )

    summary = json.loads(
        (ROOT / "adapters/trivis_sequence/v4/v4_manifest_summary.json").read_text(
            encoding="utf-8"
        )
    )
    result = {
        "architecture": best.get(
            "architecture",
            f"{args.target_frames}-frame dilated residual temporal CTC"
            if architecture == "dilated_tcn_v1"
            else f"{args.target_frames}-frame pose TCN CTC; greedy decoding",
        ),
        "split": summary,
        "protocol": {
            "selection": "minimum raw validation gloss error rate",
            "early_stopping": f"minimum improvement delta {args.min_delta}",
            "test_used_for_selection": False,
            "vocabulary": (
                "training characters plus gloss separator"
                if args.target_unit == "character"
                else (
                    "training-only SentencePiece BPE pieces plus gloss separator"
                    if args.target_unit == "subword"
                    else "training glosses only"
                )
            ),
            "target_unit": args.target_unit,
            "unknown_or_infeasible_sequences": "excluded and reported in coverage",
            "transcript_leakage": False,
            "group_or_view_holdout": False,
        },
        "data": {
            "target_vocabulary_size_including_blank": len(token_names),
            "cache": str(cache_dir.relative_to(ROOT)),
            "target_frames": args.target_frames,
            "cache_stats": cache_stats,
            "sentencepiece_model": (
                str(tokenizer_path.relative_to(ROOT)) if tokenizer_path else None
            ),
            "sentencepiece_vocab_size": (
                len(token_names) - 2 if args.target_unit == "subword" else None
            ),
        },
        "training": {
            "seed": args.seed,
            "learning_rate": args.learning_rate,
            "tokenizer_training_seconds": round(tokenizer_seconds, 2),
            "epochs_completed": len(history),
            "batch_size": args.batch_size,
            "train_seconds": round(time.perf_counter() - started, 2),
            "gpu_peak_memory_allocated_mib": round(gpu_peak_memory_mib, 2)
            if device.type == "cuda"
            else None,
            "gpu_peak_memory_reserved_mib": round(
                max(
                    (
                        epoch["peak_cuda_memory_reserved_mib"]
                        for epoch in history
                        if epoch["peak_cuda_memory_reserved_mib"] is not None
                    ),
                    default=0.0,
                ),
                2,
            )
            if device.type == "cuda"
            else None,
            "gpu_telemetry": gpu_sampler.summary() if gpu_sampler is not None else None,
            "test_evaluated": args.test or bool(args.eval_only_checkpoint),
            "evaluation_only": bool(args.eval_only_checkpoint),
        },
        "validation": best["validation"],
        "test": test_metrics,
        "checkpoint_epoch": best.get("epoch"),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256(checkpoint_path),
        "history": history,
    }
    report_path = REPORT_DIR / (
        f"{checkpoint_path.stem}_test_evaluation.json"
        if args.eval_only_checkpoint
        else f"{stem}.json"
    )
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
