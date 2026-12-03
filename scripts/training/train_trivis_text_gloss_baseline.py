#!/usr/bin/env python3
"""Train/evaluate a constrained text-to-gloss retrieval baseline on TriViS."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "adapters/trivis_sequence/trivis_text_gloss_manifest.csv"
OUT_DIR = ROOT / "research_checkpoints/text_to_gloss"
REPORT_DIR = ROOT / "research_reports/text_to_gloss"


def split_by_transcript(frame):
    keys = frame["transcript"].astype(str)
    buckets = keys.map(lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % 100)
    frame = frame.copy()
    frame["split"] = "train"
    frame.loc[buckets >= 70, "split"] = "validation"
    frame.loc[buckets >= 85, "split"] = "test"
    return frame


def exact_metrics(predicted, actual):
    exact = sum(p == a for p, a in zip(predicted, actual))
    lens = [len(a.split(" | ")) for a in actual]
    edit_approx = sum(abs(len(p.split(" | ")) - n) for p, n in zip(predicted, lens))
    return {
        "sequence_accuracy": round(exact / len(actual), 6),
        "exact_matches": exact,
        "samples": len(actual),
        "mean_gloss_count_error": round(edit_approx / len(actual), 6),
    }


def main():
    frame = pd.read_csv(MANIFEST)
    frame = split_by_transcript(frame)

    train = frame[frame["split"] == "train"].reset_index(drop=True)
    val = frame[frame["split"] == "validation"].reset_index(drop=True)
    test = frame[frame["split"] == "test"].reset_index(drop=True)

    unique_train = train.drop_duplicates(subset=["transcript"])
    exact_lookup = unique_train.set_index("transcript")["gloss_sequence"].to_dict()

    val_predictions = []
    val_actual = val["gloss_sequence"].astype(str).tolist()
    for text in val["transcript"].astype(str):
        val_predictions.append(str(exact_lookup.get(text, "")))

    test_predictions = []
    test_actual = test["gloss_sequence"].astype(str).tolist()
    for text in test["transcript"].astype(str):
        test_predictions.append(str(exact_lookup.get(text, "")))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT_DIR / "trivis_text_gloss_split_manifest.csv", index=False)

    result = {
        "architecture": "Constrained exact-transcript retrieval baseline",
        "data": {"dataset": "TriViS-MediaPipe", "train": len(train), "validation": len(val), "test": len(test), "unique_gloss_tokens": len(set(token for seq in frame["gloss_sequence"] for token in str(seq).split(" | ")))},
        "split_policy": "hash transcript; repeated transcript cannot cross splits; test not used for tuning",
        "validation": exact_metrics(val_predictions, val_actual),
        "test": exact_metrics(test_predictions, test_actual),
        "supported_text_count": len(set(text for text in train["transcript"])),
        "limitation": "retrieval only; no Vietnamese linguistic reordering model; no synchronized motion generation",
    }
    report = REPORT_DIR / "trivis_text_gloss_baseline.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
