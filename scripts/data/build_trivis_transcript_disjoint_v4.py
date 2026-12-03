#!/usr/bin/env python3
"""Create a transcript-disjoint TriViS split without changing the existing v3 split."""

import hashlib
import json
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "adapters/trivis_sequence/v3/trivis_text_sign_v3_manifest.csv"
OUT_DIR = ROOT / "adapters/trivis_sequence/v4"


def normalize_transcript(text):
    text = unicodedata.normalize("NFC", str(text)).casefold()
    characters = []
    for character in text:
        category = unicodedata.category(character)
        characters.append(character if category[0] in ("L", "N", "M") else " ")
    return " ".join("".join(characters).split())


def assign_split(normalized_transcript):
    digest = hashlib.sha256(normalized_transcript.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def main():
    frame = pd.read_csv(SOURCE)
    frame["normalized_transcript_v4"] = frame["transcript"].map(normalize_transcript)
    if frame["normalized_transcript_v4"].eq("").any():
        raise ValueError("Empty normalized transcript encountered.")
    split_by_transcript = {
        transcript: assign_split(transcript)
        for transcript in frame["normalized_transcript_v4"].unique()
    }
    frame["split_v4"] = frame["normalized_transcript_v4"].map(split_by_transcript)

    split_sets = {
        split: set(group["normalized_transcript_v4"])
        for split, group in frame.groupby("split_v4")
    }
    if any(
        split_sets[left] & split_sets[right]
        for left, right in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        )
    ):
        raise AssertionError("Transcript overlap detected in the v4 split.")

    conflicts = (
        frame.groupby("normalized_transcript_v4")["normalized_gloss_sequence"]
        .nunique()
    )
    summary = {
        "rows": len(frame),
        "unique_transcripts": int(frame["normalized_transcript_v4"].nunique()),
        "split_rows": {
            str(split): int(count)
            for split, count in frame["split_v4"].value_counts().items()
        },
        "split_unique_transcripts": {
            str(split): int(count)
            for split, count in frame.groupby("split_v4")[
                "normalized_transcript_v4"
            ].nunique().items()
        },
        "transcript_conflicts": int((conflicts > 1).sum()),
        "conflicting_transcript_rows": int(
            frame["normalized_transcript_v4"].isin(conflicts[conflicts > 1].index).sum()
        ),
        "group_counts_by_split": {
            str(split): {
                str(group): int(count)
                for group, count in frame.loc[
                    frame["split_v4"].eq(split), "group"
                ].value_counts().items()
            }
            for split in ("train", "validation", "test")
        },
        "view_counts_by_split": {
            str(split): {
                str(view): int(count)
                for view, count in frame.loc[
                    frame["split_v4"].eq(split), "view"
                ].value_counts().items()
            }
            for split in ("train", "validation", "test")
        },
        "split_policy": "sha256 of NFC/casefolded Unicode transcript; 70/15/15 buckets",
        "transcript_overlap_pairs": 0,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT_DIR / "trivis_text_sign_v4_manifest.csv", index=False)
    (OUT_DIR / "v4_manifest_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
