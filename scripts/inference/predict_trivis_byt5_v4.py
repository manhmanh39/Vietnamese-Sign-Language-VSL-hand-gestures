#!/usr/bin/env python3
"""Generate Vietnamese-to-gloss predictions with a fine-tuned TriViS v4 ByT5 checkpoint."""

import argparse
import json
import unicodedata
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from scripts.data.build_trivis_transcript_disjoint_v4 import normalize_transcript
from scripts.training.train_trivis_byt5_v4 import MODEL_NAME, MODEL_REVISION, PROMPT, encode_limited

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = (
    ROOT
    / "research_checkpoints/trivis_byt5_v4/"
    "trivis_byt5_small_transcript_disjoint_v4_byt5_small_seed123_bf16_best.pt"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="Vietnamese input sentence")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--num-beams", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("model_name") != MODEL_NAME:
        raise ValueError(f"Unexpected checkpoint model: {checkpoint.get('model_name')}")
    if checkpoint.get("model_revision") != MODEL_REVISION:
        raise ValueError("Checkpoint pretrained-model revision does not match this script.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    source_ids, truncated = encode_limited(
        tokenizer,
        PROMPT + normalize_transcript(args.text),
        int(checkpoint["max_source_length"]),
    )
    input_ids = torch.tensor([source_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=use_bf16,
    ):
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=args.max_new_tokens or checkpoint["max_new_tokens"],
            num_beams=args.num_beams or checkpoint["num_beams"],
            early_stopping=True,
        )
    gloss = " ".join(
        unicodedata.normalize("NFC", tokenizer.decode(generated[0], skip_special_tokens=True))
        .casefold()
        .split()
    )
    print(
        json.dumps(
            {
                "input_vietnamese": args.text,
                "predicted_gloss": gloss,
                "source_truncated": truncated,
                "checkpoint": str(args.checkpoint),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()