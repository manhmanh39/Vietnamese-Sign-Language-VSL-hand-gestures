#!/usr/bin/env python3
"""Evaluate one saved encoder-decoder v4 checkpoint on a specified fixed split."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from scripts.training.train_trivis_byt5_v4 import (
    MANIFEST,
    ParallelTextDataset,
    canonical_rows,
    evaluate,
    make_collator,
)

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_name = checkpoint.get("model_name")
    model_revision = checkpoint.get("model_revision")
    if not model_name or not model_revision:
        raise ValueError("Checkpoint is missing its pretrained model name or revision.")

    frame = pd.read_csv(MANIFEST)
    canonical = canonical_rows(frame)
    if canonical.groupby("transcript")["split"].nunique().gt(1).any():
        raise ValueError("Transcript crosses train/validation/test boundaries.")
    rows = canonical.loc[
        canonical["split"].eq(args.split) & ~canonical["conflict"]
    ].reset_index(drop=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision)
    dataset = ParallelTextDataset(
        rows,
        tokenizer,
        int(checkpoint["max_source_length"]),
        int(checkpoint["max_target_length"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=make_collator(tokenizer.pad_token_id),
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name, revision=model_revision
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    num_beams = args.num_beams or int(checkpoint["num_beams"])
    metrics = evaluate(
        model,
        loader,
        rows,
        tokenizer,
        device,
        int(checkpoint["max_new_tokens"]),
        num_beams,
    )
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_seed": checkpoint["seed"],
        "checkpoint_training_epoch": checkpoint["epoch"],
        "pretrained_model": model_name,
        "pretrained_revision": model_revision,
        "split": args.split,
        "selection_used_validation_only": True,
        "test_used_for_selection": False,
        "test_evaluated_once": args.split == "test",
        "clean_transcripts": len(rows),
        "source_truncated": dataset.source_truncated,
        "target_truncated": dataset.target_truncated,
        "generation": {
            "max_new_tokens": int(checkpoint["max_new_tokens"]),
            "num_beams": num_beams,
        },
        "metrics": metrics,
    }
    if args.report:
        report_path = args.report
        if not report_path.is_absolute():
            report_path = ROOT / report_path
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
