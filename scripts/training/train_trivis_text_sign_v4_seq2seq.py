#!/usr/bin/env python3
"""Train a character-level Vietnamese-to-gloss model on transcript-disjoint TriViS v4."""

import argparse
import hashlib
import json
import random
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "adapters/trivis_sequence/v4/trivis_text_sign_v4_manifest.csv"
OUT_DIR = ROOT / "research_checkpoints/text_sign_v4_seq2seq"
REPORT_DIR = ROOT / "research_reports/text_sign_v4_seq2seq"
PAD, UNK, BOS, EOS = range(4)


def canonical_rows(frame):
    rows = []
    for transcript, group in frame.groupby("normalized_transcript_v4", sort=True):
        counts = Counter(group["normalized_gloss_sequence"].astype(str))
        target = min(counts, key=lambda sequence: (-counts[sequence], sequence))
        rows.append(
            {
                "transcript": transcript,
                "target": " ".join(target.split()),
                "split": str(group["split_v4"].iloc[0]),
                "conflict": len(counts) > 1,
            }
        )
    return pd.DataFrame(rows)


class ParallelTextDataset(Dataset):
    def __init__(self, rows, input_vocab, output_vocab):
        self.samples = []
        for row in rows.itertuples(index=False):
            source = [BOS] + [
                input_vocab.get(character, UNK) for character in row.transcript
            ] + [EOS]
            target = [BOS] + [
                output_vocab.get(character, UNK) for character in row.target
            ] + [EOS]
            self.samples.append((source, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_parallel(rows):
    source_lengths = torch.tensor([len(source) for source, _ in rows], dtype=torch.long)
    target_lengths = torch.tensor([len(target) for _, target in rows], dtype=torch.long)
    source = torch.zeros((len(rows), int(source_lengths.max())), dtype=torch.long)
    target = torch.zeros((len(rows), int(target_lengths.max())), dtype=torch.long)
    for index, (source_ids, target_ids) in enumerate(rows):
        source[index, : len(source_ids)] = torch.tensor(source_ids, dtype=torch.long)
        target[index, : len(target_ids)] = torch.tensor(target_ids, dtype=torch.long)
    return source, source_lengths, target, target_lengths


class CharSeq2Seq(nn.Module):
    def __init__(self, input_vocab_size, output_vocab_size, embedding_dim=128, hidden_dim=128):
        super().__init__()
        self.input_embedding = nn.Embedding(
            input_vocab_size, embedding_dim, padding_idx=PAD
        )
        self.encoder = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=2,
            dropout=0.2,
            bidirectional=True,
            batch_first=True,
        )
        encoder_dim = hidden_dim * 2
        self.initial_state = nn.Linear(encoder_dim, encoder_dim)
        self.encoder_attention = nn.Linear(encoder_dim, encoder_dim, bias=False)
        self.decoder_attention = nn.Linear(encoder_dim, encoder_dim, bias=False)
        self.attention_score = nn.Linear(encoder_dim, 1, bias=False)
        self.output_embedding = nn.Embedding(
            output_vocab_size, embedding_dim, padding_idx=PAD
        )
        self.decoder = nn.GRUCell(embedding_dim + encoder_dim, encoder_dim)
        self.output_layer = nn.Linear(
            embedding_dim + encoder_dim * 2, output_vocab_size
        )

    def encode(self, source, source_lengths):
        embedded = self.input_embedding(source)
        encoded, hidden = self.encoder(embedded)
        summary = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        initial = torch.tanh(self.initial_state(summary))
        positions = torch.arange(source.shape[1], device=source.device)
        mask = positions.unsqueeze(0) < source_lengths.to(source.device).unsqueeze(1)
        projected = self.encoder_attention(encoded)
        return encoded, projected, initial, mask

    def attend(self, state, encoded, projected, source_mask):
        energy = self.attention_score(
            torch.tanh(projected + self.decoder_attention(state).unsqueeze(1))
        ).squeeze(-1)
        energy = energy.masked_fill(~source_mask, -1e4)
        weights = energy.softmax(dim=-1)
        context = torch.bmm(weights.unsqueeze(1), encoded).squeeze(1)
        return context

    def forward(self, source, source_lengths, target_inputs):
        encoded, projected, state, source_mask = self.encode(source, source_lengths)
        outputs = []
        for step in range(target_inputs.shape[1]):
            embedded = self.output_embedding(target_inputs[:, step])
            context = self.attend(state, encoded, projected, source_mask)
            state = self.decoder(torch.cat((embedded, context), dim=-1), state)
            outputs.append(
                self.output_layer(torch.cat((state, context, embedded), dim=-1))
            )
        return torch.stack(outputs, dim=1)

    def generate(self, source, source_lengths, max_steps):
        encoded, projected, state, source_mask = self.encode(source, source_lengths)
        current = torch.full((source.shape[0],), BOS, device=source.device)
        finished = torch.zeros(source.shape[0], dtype=torch.bool, device=source.device)
        predictions = []
        for _ in range(max_steps):
            embedded = self.output_embedding(current)
            context = self.attend(state, encoded, projected, source_mask)
            state = self.decoder(torch.cat((embedded, context), dim=-1), state)
            logits = self.output_layer(torch.cat((state, context, embedded), dim=-1))
            current = logits.argmax(dim=-1)
            current = torch.where(finished, torch.full_like(current, EOS), current)
            predictions.append(current)
            finished |= current.eq(EOS)
            if bool(finished.all()):
                break
        return torch.stack(predictions, dim=1)


def decode(ids, output_chars):
    characters = []
    for token in ids:
        token = int(token)
        if token == EOS:
            break
        if token >= 4:
            characters.append(output_chars[token - 4])
        elif token == UNK:
            characters.append("\ufffd")
    return " ".join("".join(characters).split())


def levenshtein(left, right):
    previous = list(range(len(right) + 1))
    for i, left_character in enumerate(left, 1):
        current = [i]
        for j, right_character in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left_character != right_character),
                )
            )
        previous = current
    return previous[-1]


def evaluate(model, loader, rows, output_chars, device, max_steps):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for source, source_lengths, _, _ in loader:
            generated = model.generate(
                source.to(device), source_lengths.to(device), max_steps
            ).cpu().tolist()
            predictions.extend(decode(row, output_chars) for row in generated)
    references = rows["target"].tolist()
    exact = [prediction == reference for prediction, reference in zip(predictions, references)]
    char_distance = sum(
        levenshtein(prediction, reference)
        for prediction, reference in zip(predictions, references)
    )
    reference_characters = sum(max(1, len(reference)) for reference in references)
    return {
        "samples": len(rows),
        "exact_sequence_accuracy": round(float(np.mean(exact)), 6),
        "character_error_rate": round(char_distance / reference_characters, 6),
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tag", default="corrected")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    source = pd.read_csv(MANIFEST)
    canonical = canonical_rows(source)
    if canonical.groupby("transcript")["split"].nunique().gt(1).any():
        raise ValueError("Transcript crosses train/validation/test boundaries.")
    conflict_counts = {
        split: int(
            canonical.loc[
                canonical["split"].eq(split) & canonical["conflict"]
            ].shape[0]
        )
        for split in ("train", "validation", "test")
    }
    clean = canonical.loc[~canonical["conflict"]].copy()
    train = clean.loc[clean["split"].eq("train")].reset_index(drop=True)
    validation = clean.loc[clean["split"].eq("validation")].reset_index(drop=True)
    test = clean.loc[clean["split"].eq("test")].reset_index(drop=True)

    input_characters = sorted({character for text in train["transcript"] for character in text})
    output_characters = sorted({character for text in train["target"] for character in text})
    input_vocab = {character: index + 4 for index, character in enumerate(input_characters)}
    output_vocab = {character: index + 4 for index, character in enumerate(output_characters)}
    output_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"] + output_characters

    def make_loader(rows, shuffle):
        dataset = ParallelTextDataset(rows, input_vocab, output_vocab)
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            collate_fn=collate_parallel,
            pin_memory=device.type == "cuda",
        )

    train_loader = make_loader(train, True)
    validation_loader = make_loader(validation, False)
    model = CharSeq2Seq(
        input_vocab_size=len(input_vocab) + 4,
        output_vocab_size=len(output_tokens),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    max_steps = min(256, max(len(text) for text in train["target"]) + 8)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"trivis_text_sign_char_seq2seq_{args.tag}_seed{args.seed}"
    checkpoint_path = OUT_DIR / f"{stem}_best.pt"
    best_val_cer = float("inf")
    stale_epochs = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        character_count = 0
        for source_ids, source_lengths, target_ids, target_lengths in train_loader:
            source_ids = source_ids.to(device, non_blocking=True)
            source_lengths = source_lengths.to(device, non_blocking=True)
            target_ids = target_ids.to(device, non_blocking=True)
            target_inputs = target_ids[:, :-1]
            target_outputs = target_ids[:, 1:]
            logits = model(source_ids, source_lengths, target_inputs)
            losses = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_outputs.reshape(-1),
                ignore_index=PAD,
                reduction="sum",
            )
            tokens = int(target_outputs.ne(PAD).sum())
            loss = losses / max(1, tokens)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(losses.detach())
            character_count += tokens

        validation_metrics = evaluate(
            model, validation_loader, validation, output_characters, device, max_steps
        )
        scheduler.step(validation_metrics["character_error_rate"])
        record = {
            "epoch": epoch,
            "train_character_loss": round(loss_sum / max(1, character_count), 6),
            "validation": {
                key: value
                for key, value in validation_metrics.items()
                if key != "decoded_examples"
            },
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if validation_metrics["character_error_rate"] < best_val_cer:
            best_val_cer = validation_metrics["character_error_rate"]
            stale_epochs = 0
            torch.save(
                {
                    "architecture": "character-level BiGRU attention encoder-decoder",
                    "seed": args.seed,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "input_characters": input_characters,
                    "output_tokens": output_tokens,
                    "validation": validation_metrics,
                    "max_decode_steps": max_steps,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    best = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    validation_metrics = best["validation"]
    validation_output_coverage = float(
        np.mean(
            [
                all(character in output_vocab for character in text)
                for text in validation["target"]
            ]
        )
    )
    test_metrics = None
    test_coverage = None
    if args.test:
        test_coverage = float(
            np.mean(
                [
                    all(character in output_vocab for character in text)
                    for text in test["target"]
                ]
            )
        )
        test_loader = make_loader(test, False)
        test_metrics = evaluate(model, test_loader, test, output_characters, device, max_steps)

    result = {
        "architecture": "Character-level BiGRU attention encoder-decoder",
        "protocol": {
            "split": "transcript-disjoint TriViS v4",
            "ambiguous_transcripts": "excluded from train/validation/test exact metrics",
            "selection": "minimum validation character error rate",
            "test_used_for_selection": False,
            "test_evaluated_once": args.test,
            "output": "generated gloss text; not motion generation",
        },
        "data": {
            "clean_train_transcripts": len(train),
            "clean_validation_transcripts": len(validation),
            "clean_test_transcripts": len(test),
            "conflicting_transcripts_excluded_by_split": conflict_counts,
            "input_character_vocab": len(input_characters),
            "output_character_vocab": len(output_characters),
            "validation_output_character_coverage": validation_output_coverage,
            "test_output_character_coverage": test_coverage,
        },
        "training": {
            "seed": args.seed,
            "epochs_completed": len(history),
            "batch_size": args.batch_size,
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
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
