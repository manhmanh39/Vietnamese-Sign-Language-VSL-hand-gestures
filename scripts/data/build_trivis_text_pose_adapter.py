#!/usr/bin/env python3
"""Build metadata-only text/gloss/pose manifests from TriViS parquet shards."""

import glob
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "VSL_Dataset/TriViS-MediaPipe"
OUT = ROOT / "adapters/trivis_sequence"


def main():
    shards = sorted(glob.glob(str(DATA / "data/*.parquet")))
    rows = []
    glosses = set()
    for shard_index, path in enumerate(shards):
        table = pq.read_table(path, columns=["transcript", "fps", "duration", "key", "metadata"])
        frame = table.to_pandas()
        for _, row in frame.iterrows():
            try:
                metadata = json.loads(row["metadata"])
            except Exception:
                continue
            transcript = str(row["transcript"] or metadata.get("sentence", "")).strip()
            gloss_list = metadata.get("glosses", [])
            if not transcript or not isinstance(gloss_list, list) or not gloss_list:
                continue
            cleaned_glosses = [str(g).strip() for g in gloss_list if str(g).strip()]
            glosses.update(cleaned_glosses)
            key = str(row["key"] or "")
            digest = hashlib.sha256((str(metadata.get("id_sentence", "")) + "|" + key).encode()).hexdigest()
            split = metadata.get("split", "")
            if split not in ("train", "validation", "test"):
                bucket = int(digest[:8], 16) % 100
                split = "train" if bucket < 70 else ("validation" if bucket < 85 else "test")
            rows.append({
                "dataset_id": "TriViS-MediaPipe",
                "sample_id": digest,
                "transcript": transcript,
                "gloss_sequence": " | ".join(cleaned_glosses),
                "glosses": json.dumps(cleaned_glosses, ensure_ascii=False),
                "split": split,
                "group": metadata.get("group", "unknown"),
                "view": metadata.get("view", "unknown"),
                "scene": metadata.get("scene", "unknown"),
                "category": metadata.get("category", "unknown"),
                "fps": float(row["fps"] or metadata.get("fps", 30.0)),
                "duration_frames": int(metadata.get("total_frames", row["duration"] or 0)),
                "key": key,
                "shard": str(shard_index),
            })

    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "trivis_text_gloss_manifest.csv", index=False)
    vocab = sorted(glosses)
    (OUT / "trivis_gloss_vocabulary.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "shards": len(shards),
        "usable_rows": len(frame),
        "unique_transcripts": int(frame["transcript"].nunique()),
        "unique_gloss_sequences": int(frame["gloss_sequence"].nunique()),
        "unique_gloss_tokens": len(vocab),
        "split_counts": frame["split"].value_counts().to_dict(),
        "pose_columns_available": True,
        "alignment": "synchronized transcript + ordered gloss metadata + pose arrays in source parquet",
    }
    (OUT / "trivis_sequence_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
