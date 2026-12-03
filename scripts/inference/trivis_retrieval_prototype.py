#!/usr/bin/env python3
"""Conservative text-to-gloss-to-pose retrieval prototype from TriViS."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "adapters/trivis_sequence/trivis_text_gloss_manifest.csv"
TRAIN_SPLIT = ROOT / "research_checkpoints/text_to_gloss/trivis_text_gloss_split_manifest.csv"


def build_lookup(split_manifest):
    train = split_manifest[split_manifest["split"] == "train"]
    lookup = {}
    for row in train.drop_duplicates(subset=["transcript"]).to_dict("records"):
        lookup[str(row["transcript"]).strip()] = {
            "gloss_sequence": str(row["gloss_sequence"]),
            "glosses": json.loads(row["glosses"]),
            "pose_key": str(row["key"]),
            "fps": float(row["fps"]),
            "duration_frames": int(row["duration_frames"]),
            "source": str(row["dataset_id"]),
        }
    return lookup


def retrieve(text):
    lookup = build_lookup(pd.read_csv(TRAIN_SPLIT))
    key = str(text).strip()
    if key not in lookup:
        return {"status": "unsupported", "supported": False, "message": "Không tìm thấy câu trong kho TriViS đã xác thực.", "glosses": [], "pose_key": None}
    return {"status": "supported", "supported": True, **lookup[key]}


def main():
    examples = [
        "Tôi học lớp 12.",
        "This sentence is not in the TriViS corpus.",
    ]
    for text in examples:
        print(json.dumps({"text": text, **retrieve(text)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
