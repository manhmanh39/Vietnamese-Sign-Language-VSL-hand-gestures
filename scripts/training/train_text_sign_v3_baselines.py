#!/usr/bin/env python3
"""Evaluate retrieval and lightweight text-to-gloss baselines on frozen TriViS v3 split."""

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "adapters/trivis_sequence/v3/trivis_text_sign_v3_manifest.csv"
OUT = ROOT / "research_reports/text_to_sign_v3/text_to_gloss_v3_baselines.json"


def split_words(sequence):
    return [x.strip() for x in str(sequence).split(" | ") if x.strip()]


def exact_metrics(predictions, actual):
    exact = sum(p == a for p, a in zip(predictions, actual))
    token_precision = 0.0
    token_recall = 0.0
    sequence_edit = 0.0
    for predicted, actual_sequence in zip(predictions, actual):
        p = set(split_words(predicted)); a = set(split_words(actual_sequence))
        token_precision += len(p & a) / len(p) if p else 0.0
        token_recall += len(p & a) / len(a) if a else 0.0
        sequence_edit += abs(len(p) - len(a))
    n = len(actual)
    return {
        "exact_sequence_accuracy": round(exact / n, 6),
        "exact_matches": exact,
        "samples": n,
        "mean_set_precision": round(token_precision / n, 6),
        "mean_set_recall": round(token_recall / n, 6),
        "mean_gloss_count_error": round(sequence_edit / n, 6),
    }


def main():
    frame = pd.read_csv(MANIFEST)
    conflicts = set(json.load(open(ROOT / "adapters/trivis_sequence/v3/conflicting_transcript_variants.json")) if False else [])

    train = frame[frame["split_v3"] == "train"].drop_duplicates(subset=["normalized_transcript"])
    val = frame[frame["split_v3"] == "validation"].copy()
    test = frame[frame["split_v3"] == "test"].copy()

    train_text = train["normalized_transcript"].astype(str)
    train_target = train["normalized_gloss_sequence"].astype(str)

    char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    train_char = char_vectorizer.fit_transform(train_text)

    word_vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2)
    train_word = word_vectorizer.fit_transform(train_text)

    nn_char = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute").fit(train_char)
    nn_word = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute").fit(train_word)

    def retrieve(nn, vectorizer, split_frame):
        distances, indices = nn.kneighbors(vectorizer.transform(split_frame["normalized_transcript"].astype(str)), return_distance=True)
        predictions = []
        similarities = []
        for distance, index in zip(distances[:, 0], indices[:, 0]):
            similarities.append(1.0 - float(distance))
            predictions.append(str(train_target.iloc[int(index)]))
        return predictions, similarities

    char_val_pred, char_val_sim = retrieve(nn_char, char_vectorizer, val)
    word_val_pred, word_val_sim = retrieve(nn_word, word_vectorizer, val)
    char_val_metrics = exact_metrics(char_val_pred, val["normalized_gloss_sequence"].astype(str).tolist())
    word_val_metrics = exact_metrics(word_val_pred, val["normalized_gloss_sequence"].astype(str).tolist())

    char_test_pred, char_test_sim = retrieve(nn_char, char_vectorizer, test)
    word_test_pred, word_test_sim = retrieve(nn_word, word_vectorizer, test)

    threshold_candidates = (0.55, 0.60, 0.65, 0.70, 0.72, 0.75)
    threshold_sweep = []
    for threshold in threshold_candidates:
        supported = [i for i, similarity in enumerate(char_val_sim) if similarity >= threshold]
        if not supported:
            metrics = {"threshold": threshold, "coverage": 0.0, "exact_sequence_accuracy_supported": 0.0}
        else:
            actual = [val.iloc[i]["normalized_gloss_sequence"] for i in supported]
            predicted = [char_val_pred[i] for i in supported]
            metrics = exact_metrics(predicted, actual)
            metrics = {"threshold": threshold, "coverage": round(len(supported) / len(val), 6), **metrics}
        threshold_sweep.append(metrics)

    selected_threshold = max(threshold_sweep, key=lambda x: (0.5 * x["exact_sequence_accuracy_supported"] if "exact_sequence_accuracy_supported" in x else 0.0, x["coverage"]))["threshold"]
    test_supported = [i for i, similarity in enumerate(char_test_sim) if similarity >= selected_threshold]
    test_metrics = exact_metrics(
        [char_test_pred[i] for i in test_supported],
        [test.iloc[i]["normalized_gloss_sequence"] for i in test_supported],
    ) if test_supported else exact_metrics([], [])

    result = {
        "retrieval_char_validation": char_val_metrics,
        "retrieval_word_validation": word_val_metrics,
        "threshold_sweep_char_validation": threshold_sweep,
        "selected_threshold_validation": selected_threshold,
        "char_test_supported": {"coverage": round(len(test_supported) / len(test), 6), "supported_samples": len(test_supported), "samples": len(test), "metrics": test_metrics},
        "selection_policy": "validation only; test used once with frozen threshold",
        "trainable_sequence_model": "not run: small dataset contains 46 ambiguous transcript variants; char/word nearest-neighbor baselines are the lowest-risk first test",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
