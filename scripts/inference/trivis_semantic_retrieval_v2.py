#!/usr/bin/env python3
"""Semantic text-to-gloss-to-pose retrieval for TriViS with conservative thresholds."""

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
TRAIN_SPLIT = ROOT / "research_checkpoints/text_to_gloss/trivis_text_gloss_split_manifest.csv"
OUT = ROOT / "research_reports/text_to_gloss/trivis_semantic_retrieval_v2.json"


def normalize(text):
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = re.sub(r"[^\w\sđĐ0-9]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def cosine_to_similarity(distance):
    return 1.0 - float(distance)


def build_retriever(threshold=0.72):
    frame = pd.read_csv(TRAIN_SPLIT)
    train = frame[frame["split"] == "train"].copy()
    unique = train.drop_duplicates(subset=["transcript"]).copy()
    unique["normalized"] = unique["transcript"].map(normalize)

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    matrix = vectorizer.fit_transform(unique["normalized"])
    nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
    nn.fit(matrix)

    records = []
    for row in unique.to_dict("records"):
        records.append(row)

    def retrieve(text):
        query = normalize(text)
        if not query:
            return {"status": "unsupported", "supported": False, "reason": "empty_query", "glosses": [], "pose_key": None}
        distance, index = nn.kneighbors(vectorizer.transform([query]), return_distance=True)
        similarity = cosine_to_similarity(distance[0][0])
        row = records[int(index[0][0])]
        if similarity < threshold:
            return {"status": "unsupported", "supported": False, "reason": "low_similarity", "similarity": round(similarity, 6), "glosses": [], "pose_key": None}
        return {
            "status": "supported",
            "supported": True,
            "similarity": round(similarity, 6),
            "source_transcript": str(row["transcript"]),
            "gloss_sequence": str(row["gloss_sequence"]),
            "glosses": json.loads(row["glosses"]),
            "pose_key": str(row["key"]),
            "fps": float(row["fps"]),
            "duration_frames": int(row["duration_frames"]),
            "source": str(row["dataset_id"]),
        }

    return retrieve


def main():
    retrieve = build_retriever(threshold=0.72)
    examples = [
        "Tôi học lớp 12.",
        "Mình đang học lớp 12",
        "This sentence is not in the TriViS corpus.",
    ]
    results = [{"text": text, **retrieve(text)} for text in examples]
    result = {
        "architecture": "normalized char n-gram semantic-nearest-neighbor retrieval",
        "threshold": 0.72,
        "examples": results,
        "limitation": "retrieval only; does not synthesize unseen gloss grammar or continuous motion",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
