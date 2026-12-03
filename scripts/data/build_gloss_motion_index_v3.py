#!/usr/bin/env python3
"""Build a provenance-preserving gloss-to-pose motion index from TriViS."""

import glob
import json
from collections import defaultdict

import pyarrow.parquet as pq

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "VSL_Dataset/TriViS-MediaPipe/data"
OUT = ROOT / "adapters/trivis_sequence/v3"


def normalize_gloss(text):
    import unicodedata,re
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([?.!,])", r"\1", text)
    return text


def main():
    index = defaultdict(list)
    shards = sorted(glob.glob(str(DATA / "*.parquet")))
    for shard in shards:
        table = pq.read_table(shard, columns=["key", "fps", "duration", "metadata"])
        frame = table.to_pandas()
        for _, row in frame.iterrows():
            try:
                metadata = json.loads(row["metadata"])
            except Exception:
                continue
            glosses = metadata.get("glosses", [])
            if not isinstance(glosses, list):
                continue
            for position, raw_gloss in enumerate(glosses):
                gloss = normalize_gloss(raw_gloss)
                if not gloss:
                    continue
                index[gloss].append({
                    "pose_key": str(row["key"]),
                    "group": metadata.get("group", "unknown"),
                    "view": metadata.get("view", "unknown"),
                    "scene": metadata.get("scene", "unknown"),
                    "fps": float(row["fps"] or metadata.get("fps", 30.0)),
                    "duration_frames": int(metadata.get("total_frames", row["duration"] or 0)),
                    "gloss_position": position,
                    "gloss_sequence": [normalize_gloss(g) for g in glosses],
                    "transcript": str(metadata.get("sentence", "")),
                    "source_shard": Path(shard).name,
                })

    serializable = {}
    for gloss, entries in index.items():
        dedup = {}
        for entry in entries:
            dedup.setdefault(entry["pose_key"], entry)
        serializable[gloss] = list(dedup.values())[:20]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gloss_motion_index.json").write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "indexed_glosses": len(serializable),
        "indexed_sources": sum(len(entries) for entries in serializable.values()),
        "top_gloss_counts": sorted(((gloss, len(entries)) for gloss, entries in serializable.items()), key=lambda x: -x[1])[:20],
    }
    (OUT / "gloss_motion_index_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
