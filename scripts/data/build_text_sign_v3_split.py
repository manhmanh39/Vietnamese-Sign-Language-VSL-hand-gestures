#!/usr/bin/env python3
"""Normalize TriViS text/gloss pairs and create frozen group-disjoint splits."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "adapters/trivis_sequence/trivis_text_gloss_manifest.csv"
OUT = ROOT / "adapters/trivis_sequence/v3"


def normalize_text(text):
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = text.replace("đ", "d")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_gloss(gloss):
    text = unicodedata.normalize("NFC", str(gloss)).lower()
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([?.!,])", r"\1", text)
    return text


def split_from_transcript_and_group(transcript, group):
    digest = hashlib.sha256(f"{normalize_text(transcript)}|{group}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def main():
    frame = pd.read_csv(SOURCE)
    frame["normalized_transcript"] = frame["transcript"].map(normalize_text)

    normalized_sequences = []
    conflicts = []
    for _, row in frame.iterrows():
        raw_glosses = json.loads(row["glosses"])
        glosses = [normalize_gloss(g) for g in raw_glosses]
        glosses = [g for g in glosses if g]
        normalized_sequences.append(glosses)
    frame["normalized_glosses"] = normalized_sequences
    frame["normalized_gloss_sequence"] = frame["normalized_glosses"].map(lambda xs: " | ".join(xs))

    frame["split_v3"] = [split_from_transcript_and_group(t, g) for t, g in zip(frame["normalized_transcript"], frame["group"])]

    grouped = frame.groupby("normalized_transcript")["normalized_gloss_sequence"].nunique()
    conflicting = grouped[grouped > 1]
    for transcript, count in conflicting.items():
        variants = sorted(frame.loc[frame["normalized_transcript"] == transcript, "normalized_gloss_sequence"].unique())
        conflicts.append({"normalized_transcript": transcript, "variant_count": int(count), "variants": variants})

    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "trivis_text_sign_v3_manifest.csv", index=False)

    vocab = sorted({g for seq in normalized_sequences for g in seq})
    (OUT / "v3_gloss_vocabulary.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "conflicting_transcript_variants.json").write_text(json.dumps(conflicts, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "rows": len(frame),
        "unique_normalized_transcripts": int(frame["normalized_transcript"].nunique()),
        "unique_normalized_gloss_sequences": int(frame["normalized_gloss_sequence"].nunique()),
        "gloss_tokens": len(vocab),
        "conflicting_transcripts": len(conflicts),
        "split_v3_counts": frame["split_v3"].value_counts().to_dict(),
        "group_counts": frame["group"].value_counts().to_dict(),
        "view_counts": frame["view"].value_counts().to_dict(),
    }
    (OUT / "v3_manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
