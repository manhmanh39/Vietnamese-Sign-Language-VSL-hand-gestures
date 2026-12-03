#!/usr/bin/env python3
"""Build a clean SignConnect RGB adapter for explicit VieSign-10K label overlap."""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "VSL_Dataset"
OUT = DATA / "adapters" / "signconnect_viesign_overlap"


def normalize_label(value):
    return " ".join(str(value).strip().lower().replace("_", " ").split())


def recording_key(video_name):
    stem = Path(video_name).stem
    return re.sub(r"[BNT]$", "", stem)


def hash_split(recording_key_value, seed=20261201):
    digest = hashlib.sha256(f"{seed}:{recording_key_value}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "excluded_test_holdout"


def main():
    vie = pd.read_csv(ROOT / "data" / "processed" / "islr_manifest.csv")
    label_to_id = vie[["gloss_sequence", "class_id"]].drop_duplicates().set_index("gloss_sequence")["class_id"].to_dict()
    label_to_id = {normalize_label(k): int(v) for k, v in label_to_id.items()}

    sign = pd.read_csv(DATA / "SignConnect" / "Text" / "label.csv")
    rows = []
    for row in sign.to_dict("records"):
        label = normalize_label(row["LABEL"])
        if label not in label_to_id:
            continue
        video_name = str(row["VIDEO"])
        video_path = DATA / "SignConnect" / "Videos" / video_name
        if not video_path.exists():
            continue
        key = recording_key(video_name)
        rows.append({
            "sample_id": f"SignConnect:{row['ID']}:{key}",
            "dataset_id": "SignConnect",
            "signer_id": "unknown",
            "recording_key": key,
            "video_path": str(video_path.relative_to(ROOT)),
            "gloss_sequence": label,
            "class_id": label_to_id[label],
            "annotation_type": "isolated_sign_or_short_lexical_item",
            "split": hash_split(key),
        })

    df = pd.DataFrame(rows)
    # Keep one recording variant per recording_key and only the compatible label.
    df = df.sort_values(["recording_key", "LABEL" if "LABEL" in df else "gloss_sequence"], kind="stable") if False else df.sort_values(["recording_key", "sample_id"], kind="stable")
    df = df.drop_duplicates(subset=["recording_key", "gloss_sequence"])

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "signconnect_overlap_manifest.csv", index=False)
    summary = {
        "source": "SignConnect/Text/label.csv",
        "license_status": "MIT",
        "compatible_viesign_labels": int(df["gloss_sequence"].nunique()),
        "deduplicated_recordings": len(df),
        "splits": df["split"].value_counts().to_dict(),
        "dedup_key": "recording_key removes B/N/T variants",
        "test_policy": "excluded_test_holdout; never mixed into VieSign-10K test",
    }
    (OUT / "adapter_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
