#!/usr/bin/env python3
"""Validate TriViS semantic retrieval thresholds, then evaluate frozen test once."""

import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "research_checkpoints/text_to_gloss/trivis_text_gloss_split_manifest.csv"
OUT = ROOT / "research_reports/text_to_gloss/trivis_semantic_retrieval_evaluation.json"


def normalize(text):
    import re, unicodedata
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = re.sub(r"[^\w\sđ0-9]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def evaluate(frame, train, threshold, vectorizer=None, unique=None, nn=None):
    if vectorizer is None:
        unique = train.drop_duplicates(subset=["transcript"])
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        train_matrix = vectorizer.fit_transform(unique["normalized"])
        nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
        nn.fit(train_matrix)
    exact = 0
    supported = 0
    total = len(frame)
    gloss_count_error = 0
    for row in frame.to_dict("records"):
        distance, index = nn.kneighbors(vectorizer.transform([normalize(row["transcript"])]), return_distance=True)
        similarity = 1.0 - float(distance[0][0])
        if similarity < threshold:
            continue
        supported += 1
        predicted = str(unique.iloc[int(index[0][0])]["gloss_sequence"])
        actual = str(row["gloss_sequence"])
        exact += predicted == actual
        gloss_count_error += abs(len(predicted.split(" | ")) - len(actual.split(" | ")))
    denominator = supported if supported else 1
    return {
        "threshold": threshold,
        "sequence_accuracy_supported": round(exact / denominator, 6),
        "coverage": round(supported / total, 6),
        "exact_matches_supported": exact,
        "supported_samples": supported,
        "samples": total,
        "mean_gloss_count_error_supported": round(gloss_count_error / denominator, 6),
    }


def main():
    frame = pd.read_csv(SPLIT)
    frame["normalized"] = frame["transcript"].map(normalize)
    train = frame[frame["split"] == "train"].copy()
    train["normalized"] = train["transcript"].map(normalize)
    val = frame[frame["split"] == "validation"].copy()
    test = frame[frame["split"] == "test"].copy()

    unique = train.drop_duplicates(subset=["transcript"])
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    train_matrix = vectorizer.fit_transform(unique["normalized"])
    nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
    nn.fit(train_matrix)

    def cached_metrics(split_frame, threshold):
        distances, indices = nn.kneighbors(vectorizer.transform(split_frame["normalized"]), return_distance=True)
        exact = 0
        supported = 0
        gloss_count_error = 0
        rows = split_frame.reset_index(drop=True)
        for row_index, (distance, index) in enumerate(zip(distances[:, 0], indices[:, 0])):
            similarity = 1.0 - float(distance)
            if similarity < threshold:
                continue
            supported += 1
            predicted = str(unique.iloc[int(index)]["gloss_sequence"])
            actual = str(rows.iloc[row_index]["gloss_sequence"])
            exact += predicted == actual
            gloss_count_error += abs(len(predicted.split(" | ")) - len(actual.split(" | ")))
        denominator = supported if supported else 1
        return {
            "threshold": threshold,
            "sequence_accuracy_supported": round(exact / denominator, 6),
            "coverage": round(supported / len(rows), 6),
            "exact_matches_supported": exact,
            "supported_samples": supported,
            "samples": len(rows),
            "mean_gloss_count_error_supported": round(gloss_count_error / denominator, 6),
        }

    val_sweep = [cached_metrics(val, threshold) for threshold in (0.60, 0.65, 0.70, 0.72, 0.75, 0.80, 0.85)]
    selected = max(val_sweep, key=lambda x: (0.5 * x["sequence_accuracy_supported"] + 0.5 * x["coverage"], x["coverage"]))
    threshold = selected["threshold"]
    test_metrics = cached_metrics(test, threshold)

    result = {
        "selection_policy": "validation only; test not used for threshold selection",
        "validation_sweep": val_sweep,
        "selected_threshold": threshold,
        "test": test_metrics,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
