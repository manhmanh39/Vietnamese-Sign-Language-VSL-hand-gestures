#!/usr/bin/env python3
"""Fine-tune pretrained ByT5 for transcript-disjoint Vietnamese-to-gloss translation."""

import argparse
import hashlib
import json
import random
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from scripts.training.train_trivis_text_sign_v4_seq2seq import MANIFEST, canonical_rows, levenshtein

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "google/byt5-small"
MODEL_REVISION = "68377bdc18a2ffec8a0533fef03b1c513a4dd49d"
PROMPT = "translate Vietnamese to Vietnamese Sign Language gloss: "
OUT_DIR = ROOT / "research_checkpoints/trivis_byt5_v4"
REPORT_DIR = ROOT / "research_reports/trivis_byt5_v4"


def normalize_gloss(text):
    text = unicodedata.normalize("NFC", str(text)).casefold()
    return " ".join(text.split())


def encode_limited(tokenizer, text, max_length):
    token_ids = tokenizer.encode(text, add_special_tokens=True)
    truncated = len(token_ids) > max_length
    if truncated:
        token_ids = token_ids[: max_length - 1] + [tokenizer.eos_token_id]
    return token_ids, truncated


class ParallelTextDataset(Dataset):
    def __init__(self, rows, tokenizer, max_source_length, max_target_length):
        self.samples = []
        self.source_truncated = 0
        self.target_truncated = 0
        self.source_unknown_tokens = 0
        self.target_unknown_tokens = 0
        for row in rows.itertuples(index=False):
            source_ids, source_truncated = encode_limited(
                tokenizer, PROMPT + row.transcript, max_source_length
            )
            target_ids, target_truncated = encode_limited(
                tokenizer, normalize_gloss(row.target), max_target_length
            )
            self.source_truncated += int(source_truncated)
            self.target_truncated += int(target_truncated)
            if tokenizer.unk_token_id is not None:
                self.source_unknown_tokens += source_ids.count(tokenizer.unk_token_id)
                self.target_unknown_tokens += target_ids.count(tokenizer.unk_token_id)
            self.samples.append((source_ids, target_ids))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def make_collator(pad_token_id):
    def collate(rows):
        source_length = max(len(source) for source, _ in rows)
        target_length = max(len(target) for _, target in rows)
        source = torch.full((len(rows), source_length), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(source)
        labels = torch.full((len(rows), target_length), -100, dtype=torch.long)
        for index, (source_ids, target_ids) in enumerate(rows):
            source[index, : len(source_ids)] = torch.tensor(source_ids)
            attention_mask[index, : len(source_ids)] = 1
            labels[index, : len(target_ids)] = torch.tensor(target_ids)
        return {
            "input_ids": source,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, 1):
        current = [i]
        for j, right_item in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def evaluate(model, loader, rows, tokenizer, device, max_new_tokens, num_beams):
    model.eval()
    previous_use_cache = model.config.use_cache
    model.config.use_cache = True
    predictions = []
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                early_stopping=True,
            )
            predictions.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    model.config.use_cache = previous_use_cache

    references = [normalize_gloss(text) for text in rows["target"]]
    predictions = [normalize_gloss(text) for text in predictions]
    exact = [prediction == reference for prediction, reference in zip(predictions, references)]
    character_errors = sum(
        levenshtein(prediction, reference)
        for prediction, reference in zip(predictions, references)
    )
    reference_characters = sum(max(1, len(reference)) for reference in references)
    token_errors = sum(
        edit_distance(prediction.split("|"), reference.split("|"))
        for prediction, reference in zip(predictions, references)
    )
    reference_tokens = sum(max(1, len(reference.split("|"))) for reference in references)
    return {
        "samples": len(rows),
        "exact_sequence_accuracy": round(float(np.mean(exact)), 6),
        "character_error_rate": round(character_errors / reference_characters, 6),
        "gloss_token_error_rate": round(token_errors / reference_tokens, 6),
        "decoded_examples": [
            {"reference": reference, "prediction": prediction}
            for prediction, reference in list(zip(predictions, references))[:8]
        ],
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-source-length", type=int, default=192)
    parser.add_argument("--max-target-length", type=int, default=160)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--num-beams", type=int, default=2)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--tag", default="seed123")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(MANIFEST)
    canonical = canonical_rows(manifest)
    if canonical.groupby("transcript")["split"].nunique().gt(1).any():
        raise ValueError("Transcript crosses train/validation/test boundaries.")
    clean = canonical.loc[~canonical["conflict"]].copy()
    train = clean.loc[clean["split"].eq("train")].reset_index(drop=True)
    validation = clean.loc[clean["split"].eq("validation")].reset_index(drop=True)
    test = clean.loc[clean["split"].eq("test")].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, revision=args.model_revision
    )
    collate = make_collator(tokenizer.pad_token_id)

    def make_loader(rows, shuffle, batch_size):
        dataset = ParallelTextDataset(
            rows, tokenizer, args.max_source_length, args.max_target_length
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            pin_memory=device.type == "cuda",
        )
        return dataset, loader

    train_data, train_loader = make_loader(train, True, args.batch_size)
    validation_data, validation_loader = make_loader(
        validation, False, args.batch_size
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_name, revision=args.model_revision
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=0.01
    )
    steps_per_epoch = (len(train_loader) + args.gradient_accumulation_steps - 1) // (
        args.gradient_accumulation_steps
    )
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.05)),
        num_training_steps=total_steps,
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"trivis_byt5_small_transcript_disjoint_v4_{args.tag}"
    checkpoint_path = OUT_DIR / f"{stem}_best.pt"
    best_val_cer = float("inf")
    stale_epochs = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_batches = 0
        for batch_index, batch in enumerate(train_loader):
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                loss = model(**batch).loss
            loss.div(args.gradient_accumulation_steps).backward()
            is_update = (
                (batch_index + 1) % args.gradient_accumulation_steps == 0
                or batch_index + 1 == len(train_loader)
            )
            if is_update:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach())
            total_batches += 1

        validation_metrics = evaluate(
            model,
            validation_loader,
            validation,
            tokenizer,
            device,
            args.max_new_tokens,
            args.num_beams,
        )
        record = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(1, total_batches), 6),
            "validation": {
                key: value
                for key, value in validation_metrics.items()
                if key != "decoded_examples"
            },
            "learning_rate": scheduler.get_last_lr()[0],
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

        if validation_metrics["character_error_rate"] < best_val_cer:
            best_val_cer = validation_metrics["character_error_rate"]
            stale_epochs = 0
            torch.save(
                {
                    "model_name": args.model_name,
                    "model_revision": args.model_revision,
                    "seed": args.seed,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "validation": validation_metrics,
                    "max_source_length": args.max_source_length,
                    "max_target_length": args.max_target_length,
                    "max_new_tokens": args.max_new_tokens,
                    "num_beams": args.num_beams,
                    "prompt": PROMPT,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    best = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    model.gradient_checkpointing_disable()
    validation_metrics = best["validation"]
    test_metrics = None
    test_data = None
    if args.test:
        test_data, test_loader = make_loader(test, False, args.batch_size)
        test_metrics = evaluate(
            model,
            test_loader,
            test,
            tokenizer,
            device,
            args.max_new_tokens,
            args.num_beams,
        )

    result = {
        "architecture": f"{args.model_name} fine-tuned as Vietnamese-to-gloss encoder-decoder",
        "pretrained_model": {
            "name": args.model_name,
            "revision": args.model_revision,
            "tokenizer": type(tokenizer).__name__,
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "tokenizer_unknown_token_id": tokenizer.unk_token_id,
        },
        "protocol": {
            "split": "transcript-disjoint TriViS v4",
            "ambiguous_transcripts": "excluded from train/validation/test exact metrics",
            "selection": "minimum validation character error rate",
            "test_used_for_selection": False,
            "test_evaluated_once": args.test,
            "output": "generated gloss text; motion is not generated",
            "prompt": PROMPT,
        },
        "data": {
            "clean_train_transcripts": len(train),
            "clean_validation_transcripts": len(validation),
            "clean_test_transcripts": len(test),
            "conflicting_transcripts_excluded_by_split": {
                split: int(
                    canonical.loc[
                        canonical["split"].eq(split) & canonical["conflict"]
                    ].shape[0]
                )
                for split in ("train", "validation", "test")
            },
            "max_source_length": args.max_source_length,
            "max_target_length": args.max_target_length,
            "train_source_truncated": train_data.source_truncated,
            "train_target_truncated": train_data.target_truncated,
            "validation_source_truncated": validation_data.source_truncated,
            "validation_target_truncated": validation_data.target_truncated,
            "test_source_truncated": test_data.source_truncated if test_data else None,
            "test_target_truncated": test_data.target_truncated if test_data else None,
            "train_source_unknown_tokens": train_data.source_unknown_tokens,
            "train_target_unknown_tokens": train_data.target_unknown_tokens,
            "validation_source_unknown_tokens": validation_data.source_unknown_tokens,
            "validation_target_unknown_tokens": validation_data.target_unknown_tokens,
            "test_source_unknown_tokens": test_data.source_unknown_tokens if test_data else None,
            "test_target_unknown_tokens": test_data.target_unknown_tokens if test_data else None,
            "tokenizer_note": (
                "Byte-tokenizer representability is not semantic support coverage."
                if args.model_name == MODEL_NAME
                else "Unknown-token counts do not measure semantic support coverage."
            ),
        },
        "training": {
            "seed": args.seed,
            "epochs_completed": len(history),
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
            "learning_rate": args.learning_rate,
            "mixed_precision": "bfloat16" if use_bf16 else "float32",
            "train_seconds": round(time.perf_counter() - started, 2),
            "test_evaluated": args.test,
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256(checkpoint_path),
        "history": history,
    }
    report_path = REPORT_DIR / f"{stem}.json"
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "history"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
