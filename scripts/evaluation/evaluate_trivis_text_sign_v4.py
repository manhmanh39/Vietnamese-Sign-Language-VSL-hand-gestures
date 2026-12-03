#!/usr/bin/env python3
"""Evaluate selective text-to-gloss retrieval on the transcript-disjoint TriViS v4 split."""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "adapters/trivis_sequence/v4/trivis_text_sign_v4_manifest.csv"
OUT = ROOT / "research_reports/text_to_sign_v4/transcript_disjoint_retrieval.json"


def canonical_rows(frame):
    rows = []
    for transcript, group in frame.groupby("normalized_transcript_v4", sort=True):
        counts = Counter(group["normalized_gloss_sequence"].astype(str))
        target = min(
            counts,
            key=lambda sequence: (-counts[sequence], sequence),
        )
        rows.append(
            {
                "normalized_transcript_v4": transcript,
                "normalized_gloss_sequence": target,
                "split_v4": str(group["split_v4"].iloc[0]),
                "is_conflict": len(counts) > 1,
                "recording_variants": len(group),
                "gloss_variants": len(counts),
            }
        )
    return pd.DataFrame(rows)


def normalize_query(text):
    text = unicodedata.normalize("NFC", str(text)).casefold()
    return " ".join(
        "".join(
            character
            if unicodedata.category(character)[0] in ("L", "N", "M")
            else " "
            for character in text
        ).split()
    )


def score(prediction, reference):
    predicted = [token.strip() for token in prediction.split("|") if token.strip()]
    expected = [token.strip() for token in reference.split("|") if token.strip()]
    predicted_set, expected_set = set(predicted), set(expected)
    return (
        prediction == reference,
        len(predicted_set & expected_set) / max(1, len(predicted_set)),
        len(predicted_set & expected_set) / max(1, len(expected_set)),
    )


def evaluate(predictions, similarities, references, threshold):
    accepted = similarities >= threshold
    supported_indices = np.flatnonzero(accepted)
    exact = []
    precision = []
    recall = []
    for index in supported_indices:
        is_exact, token_precision, token_recall = score(
            predictions[index], references[index]
        )
        exact.append(is_exact)
        precision.append(token_precision)
        recall.append(token_recall)
    total_exact = [
        score(prediction, reference)[0]
        for prediction, reference in zip(predictions, references)
    ]
    return {
        "threshold": round(float(threshold), 6),
        "coverage": round(float(accepted.mean()) if len(accepted) else 0.0, 6),
        "supported_samples": int(accepted.sum()),
        "samples": len(references),
        "exact_sequence_accuracy_supported": round(
            float(np.mean(exact)) if exact else 0.0, 6
        ),
        "exact_sequence_accuracy_all": round(
            float(np.mean(total_exact)) if total_exact else 0.0, 6
        ),
        "mean_set_precision_supported": round(
            float(np.mean(precision)) if precision else 0.0, 6
        ),
        "mean_set_recall_supported": round(
            float(np.mean(recall)) if recall else 0.0, 6
        ),
    }


def fit_and_retrieve(method, train_text, train_targets, query_text):
    if method == "character_tfidf":
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=1,
            sublinear_tf=True,
        )
    else:
        vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
    train_matrix = vectorizer.fit_transform(train_text)
    query_matrix = vectorizer.transform(query_text)
    neighbor = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
    neighbor.fit(train_matrix)
    distances, indices = neighbor.kneighbors(query_matrix)
    predictions = [train_targets[int(index)] for index in indices[:, 0]]
    similarities = 1.0 - distances[:, 0]
    return predictions, similarities


def main():
    source = pd.read_csv(MANIFEST)
    canonical = canonical_rows(source)
    if canonical["normalized_transcript_v4"].duplicated().any():
        raise ValueError("Canonical transcript table contains duplicate transcripts.")
    if canonical.groupby("normalized_transcript_v4")["split_v4"].nunique().gt(1).any():
        raise ValueError("Transcript crosses train/validation/test boundaries.")

    conflict_counts = {
        split: int(
            canonical.loc[
                canonical["split_v4"].eq(split) & canonical["is_conflict"]
            ].shape[0]
        )
        for split in ("train", "validation", "test")
    }
    clean = canonical.loc[~canonical["is_conflict"]].copy()
    train = clean.loc[clean["split_v4"].eq("train")]
    validation = clean.loc[clean["split_v4"].eq("validation")]
    test = clean.loc[clean["split_v4"].eq("test")]
    train_text = train["normalized_transcript_v4"].tolist()
    train_targets = train["normalized_gloss_sequence"].tolist()

    val_results = {}
    test_results = {}
    chosen_thresholds = {}
    test_predictions = {}
    for method in ("character_tfidf", "word_tfidf"):
        val_predictions, val_similarities = fit_and_retrieve(
            method,
            train_text,
            train_targets,
            validation["normalized_transcript_v4"].tolist(),
        )
        val_references = validation["normalized_gloss_sequence"].tolist()
        threshold_candidates = sorted(
            {
                0.0,
                *np.quantile(val_similarities, np.linspace(0.0, 1.0, 101)).tolist(),
            }
        )
        sweep = [
            evaluate(
                val_predictions,
                val_similarities,
                val_references,
                threshold,
            )
            for threshold in threshold_candidates
        ]
        eligible = [row for row in sweep if row["coverage"] >= 0.8]
        best = max(
            eligible,
            key=lambda row: (
                row["exact_sequence_accuracy_supported"],
                row["coverage"],
            ),
        )
        val_results[method] = {
            "best_at_coverage_at_least_0_8": best,
            "all_thresholds": sweep,
        }
        chosen_thresholds[method] = best["threshold"]

    selected_method = max(
        val_results,
        key=lambda method: (
            val_results[method]["best_at_coverage_at_least_0_8"][
                "exact_sequence_accuracy_supported"
            ],
            val_results[method]["best_at_coverage_at_least_0_8"]["coverage"],
        ),
    )
    test_text = test["normalized_transcript_v4"].tolist()
    test_references = test["normalized_gloss_sequence"].tolist()
    test_prediction, test_similarity = fit_and_retrieve(
        selected_method, train_text, train_targets, test_text
    )
    test_results[selected_method] = evaluate(
        test_prediction,
        test_similarity,
        test_references,
        chosen_thresholds[selected_method],
    )
    test_results[selected_method]["unfiltered"] = evaluate(
        test_prediction, test_similarity, test_references, -1.0
    )
    test_predictions[selected_method] = test_prediction

    result = {
        "protocol": {
            "unit": "one row per unique NFC/casefolded transcript",
            "split": "v4 transcript-grouped 70/15/15 split",
            "ambiguous_transcripts": "excluded from model fitting and exact evaluation",
            "threshold_selection": "validation only; maximize exact accuracy subject to >=80% coverage",
            "test_evaluated_once": True,
            "target_is_retrieval_not_generated_translation": True,
        },
        "data": {
            "unique_transcripts": len(canonical),
            "clean_train_transcripts": len(train),
            "clean_validation_transcripts": len(validation),
            "clean_test_transcripts": len(test),
            "conflicting_transcripts_excluded_by_split": conflict_counts,
            "training_gloss_vocabulary": int(
                len(
                    {
                        token.strip()
                        for sequence in train_targets
                        for token in sequence.split("|")
                        if token.strip()
                    }
                )
            ),
        },
        "validation": val_results,
        "selected_method": selected_method,
        "selected_threshold": chosen_thresholds[selected_method],
        "test": test_results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
