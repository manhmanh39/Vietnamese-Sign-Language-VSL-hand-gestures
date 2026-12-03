#!/usr/bin/env python3
"""Adapters for ViSignLanguage-Video and SignConnect exact 420-class overlap."""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "VSL_Dataset"
OUT = ROOT / "adapters/research_video"


def normalize(value):
    return " ".join(str(value).strip().lower().replace("_", " ").split())


def hash_split(sample_id, seed=20261201):
    bucket = int(hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "excluded_test_holdout"


def main():
    vie = pd.read_csv(ROOT / "data/processed/islr_manifest.csv")
    vie_map = vie[["gloss_sequence", "class_id"]].drop_duplicates()
    vie_map["normalized"] = vie_map["gloss_sequence"].map(normalize)
    vie_map = vie_map.set_index("normalized")["class_id"].to_dict()

    visign = pd.read_csv(DATA / "ViSignLanguage-Video/train_split.csv")
    visign["normalized"] = visign["label"].map(normalize)
    visign = visign[visign["normalized"].isin(vie_map)].copy()
    visign["class_id"] = visign["normalized"].map(vie_map)
    visign_dir = DATA / "ViSignLanguage-Video/extracted_research/train"
    visign_dir.mkdir(parents=True, exist_ok=True)
    import zipfile
    with zipfile.ZipFile(DATA / "ViSignLanguage-Video/dataset.zip") as archive:
        for _, row in visign.iterrows():
            member = str(row["filepath"])
            destination = visign_dir / Path(member).name
            if not destination.exists() and member in archive.namelist():
                destination.write_bytes(archive.read(member))
    visign["video_path"] = visign["filename"].map(lambda name: str((visign_dir / name).relative_to(ROOT)))
    visign["signer_id"] = "unknown"

    sign = pd.read_csv(DATA / "SignConnect/Text/label.csv")
    sign["normalized"] = sign["LABEL"].map(normalize)
    sign = sign[sign["normalized"].isin(vie_map)].copy()
    sign["class_id"] = sign["normalized"].map(vie_map)
    sign["recording_key"] = sign["VIDEO"].map(lambda v: re.sub(r"[BNT]\.mp4$", ".mp4", str(v)))
    sign["video_path"] = sign["VIDEO"].map(lambda v: str((DATA / "SignConnect/Videos" / v).relative_to(ROOT)))
    sign = sign.sort_values(["recording_key", "ID"], kind="stable").drop_duplicates(["recording_key", "normalized"])

    sign_rows = []
    for row in sign.to_dict("records"):
        sign_rows.append({
            "dataset_id": "SignConnect",
            "sample_id": f"SignConnect:{row['ID']}:{row['recording_key']}",
            "video_path": row["video_path"],
            "gloss_sequence": row["normalized"],
            "class_id": int(row["class_id"]),
            "signer_id": "unknown",
            "annotation_type": "isolated_sign_or_short_lexical_item",
            "split": hash_split(f"SignConnect:{row['ID']}:{row['recording_key']}"),
        })

    visign_rows = []
    for row in visign.to_dict("records"):
        visign_rows.append({
            "dataset_id": "ViSignLanguage-Video",
            "sample_id": f"ViSignLanguage:{row['filename']}",
            "video_path": row["video_path"],
            "gloss_sequence": row["normalized"],
            "class_id": int(row["class_id"]),
            "signer_id": "unknown",
            "annotation_type": "isolated_video",
            "split": "excluded_test_holdout" if str(row["split"]).strip() not in ("train", "val") else "train",
        })

    all_rows = sign_rows + visign_rows
    adapter = pd.DataFrame(all_rows)
    adapter = adapter[adapter["video_path"].map(lambda p: (ROOT / p).exists())].copy()

    OUT.mkdir(parents=True, exist_ok=True)
    adapter.to_csv(OUT / "crossdataset_rgb_manifest.csv", index=False)
    summary = {
        "total_existing_videos": len(adapter),
        "source_counts": adapter["dataset_id"].value_counts().to_dict(),
        "classes": adapter["gloss_sequence"].nunique(),
        "overlap_method": "exact normalized gloss match to VieSign-10K class_id",
        "signer_policy": "unknown signer; excluded test holdout; no VieSign test mixed",
        "split_counts": adapter["split"].value_counts().to_dict(),
    }
    (OUT / "crossdataset_rgb_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
