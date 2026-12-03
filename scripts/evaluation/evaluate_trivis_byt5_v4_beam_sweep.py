#!/usr/bin/env python3
"""Compare encoder-decoder beam widths on transcript-disjoint validation data."""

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
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--beams", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if any(beam < 1 for beam in args.beams):
        raise ValueError("Beam counts must be positive integers.")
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
    validation = canonical.loc[
        canonical["split"].eq("validation") & ~canonical["conflict"]
    ].reset_index(drop=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision)
    dataset = ParallelTextDataset(
        validation,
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

    results = {}
    for beam_count in dict.fromkeys(args.beams):
        results[str(beam_count)] = evaluate(
            model,
            loader,
            validation,
            tokenizer,
            device,
            int(checkpoint["max_new_tokens"]),
            beam_count,
        )
        print(
            json.dumps(
                {
                    "beams": beam_count,
                    **{
                        key: value
                        for key, value in results[str(beam_count)].items()
                        if key != "decoded_examples"
                    },
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    selected_beams = min(
        (int(beam) for beam in results),
        key=lambda beam: (
            results[str(beam)]["character_error_rate"],
            -results[str(beam)]["exact_sequence_accuracy"],
            beam,
        ),
    )
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_seed": checkpoint["seed"],
        "checkpoint_training_epoch": checkpoint["epoch"],
        "pretrained_model": model_name,
        "pretrained_revision": model_revision,
        "split": "transcript-disjoint TriViS v4 validation",
        "selection_metric": "minimum character error rate",
        "test_evaluated": False,
        "validation_samples": len(validation),
        "source_truncated": dataset.source_truncated,
        "target_truncated": dataset.target_truncated,
        "max_new_tokens": int(checkpoint["max_new_tokens"]),
        "beam_sweep": results,
        "selected_beams": selected_beams,
    }
    report_path = args.report
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "report": str(report_path),
                "selected_beams": selected_beams,
                "validation_cer": results[str(selected_beams)]["character_error_rate"],
                "test_evaluated": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
