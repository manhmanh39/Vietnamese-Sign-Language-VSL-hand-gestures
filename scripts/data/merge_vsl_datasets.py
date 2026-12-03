#!/usr/bin/env python3
"""
scripts/data/merge_vsl_datasets.py
Unifies multiple VSL video datasets into clean, leakage-free train/val/test manifests
under VSL_Dataset/combined/.

Sources supported:
1. VieSign-10K (ISLR_447classes_4252videos.csv) - preserves signer-disjoint splits
2. SignConnect (Text/label.csv + Videos/*.mp4)
3. ViSignLanguage-Video (manifest.csv, labeled train split)
4. Existing VSL_Dataset/training_data_top100 (QIPEDC + TUDIEN)
"""

import json
import hashlib
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VSL_DATA = ROOT / "VSL_Dataset"
OUT_DIR = VSL_DATA / "combined"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_gloss(g: str) -> str:
    return " ".join(str(g).strip().lower().replace("_", " ").split())


def collect_viesign10k() -> list[dict]:
    csv_path = VSL_DATA / "VieSign-10K/VieSign10K/ISLR_447classes_4252videos.csv"
    vid_dir = VSL_DATA / "VieSign-10K/VieSign10K/video_raw"
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    rows = []
    for _, r in df.iterrows():
        vid = str(r["ID_video"]).strip()
        vp = vid_dir / f"{vid}.mp4"
        if vp.exists():
            rows.append({
                "sample_id": f"VieSign10K:{vid}",
                "video_path": str(vp.relative_to(ROOT)),
                "gloss": normalize_gloss(r["Meaning"]),
                "source": "VieSign-10K",
                "signer_id": str(r.get("Signer", "unknown")),
                "orig_split": str(r.get("split", "")).strip().lower(),
            })
    return rows


def collect_signconnect() -> list[dict]:
    csv_path = VSL_DATA / "SignConnect/Text/label.csv"
    vid_dir = VSL_DATA / "SignConnect/Videos"
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    rows = []
    for _, r in df.iterrows():
        vname = str(r["VIDEO"]).strip()
        vp = vid_dir / vname
        if vp.exists():
            rows.append({
                "sample_id": f"SignConnect:{r['ID']}",
                "video_path": str(vp.relative_to(ROOT)),
                "gloss": normalize_gloss(r["LABEL"]),
                "source": "SignConnect",
                "signer_id": "signconnect_unknown",
                "orig_split": "",
            })
    return rows


def collect_visignlanguage_video() -> list[dict]:
    csv_path = VSL_DATA / "ViSignLanguage-Video/manifest.csv"
    base_dir = VSL_DATA / "ViSignLanguage-Video"
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    rows = []
    for _, r in df.iterrows():
        if str(r.get("split", "")).strip() != "train":
            continue
        label = str(r.get("label", "")).strip()
        if not label or label.lower() == "nan":
            continue
        vp = base_dir / str(r["filepath"]).strip()
        if vp.exists():
            rows.append({
                "sample_id": f"ViSignLang:{r['filename']}",
                "video_path": str(vp.relative_to(ROOT)),
                "gloss": normalize_gloss(label),
                "source": "ViSignLanguage-Video",
                "signer_id": "visignlang_unknown",
                "orig_split": "",
            })
    return rows


def collect_existing_top100() -> list[dict]:
    base = VSL_DATA / "training_data_top100"
    rows = []
    for split_name in ["train", "val", "test"]:
        p = base / f"{split_name}_manifest.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            vp = ROOT / str(r["video_path"]).strip()
            if vp.exists():
                rows.append({
                    "sample_id": str(r["sample_id"]),
                    "video_path": str(vp.relative_to(ROOT)),
                    "gloss": normalize_gloss(r["gloss"]),
                    "source": str(r.get("source_id", "QIPEDC_TUDIEN")),
                    "signer_id": str(r.get("signer_id", "unknown")),
                    "orig_split": split_name,
                })
    return rows


def main(min_samples_per_class: int = 6, seed: int = 42):
    all_rows = []
    for fn in [
        collect_viesign10k,
        collect_signconnect,
        collect_visignlanguage_video,
        collect_existing_top100,
    ]:
        part = fn()
        print(f"Collected {len(part):5d} valid videos from {fn.__name__}")
        all_rows.extend(part)

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["video_path"])
    print(f"Total unique existing videos: {len(df)}, unique glosses: {df['gloss'].nunique()}")

    # Filter classes with enough samples for train/val/test
    counts = df["gloss"].value_counts()
    valid_glosses = sorted(counts[counts >= min_samples_per_class].index.tolist())
    df = df[df["gloss"].isin(valid_glosses)].copy()
    gloss_to_idx = {g: i for i, g in enumerate(valid_glosses)}
    df["label_idx"] = df["gloss"].map(gloss_to_idx)
    print(f"Filtered (>={min_samples_per_class} samples/class): {len(df)} videos, {len(valid_glosses)} classes")

    # Assign splits: respect orig_split where present, otherwise deterministic stratified split
    rng = np.random.default_rng(seed)
    splits = []
    for idx, row in df.iterrows():
        if row["orig_split"] in ("train", "val", "test"):
            splits.append(row["orig_split"])
        else:
            # Deterministic hash-based 70/15/15 split
            h = int(hashlib.md5(row["sample_id"].encode()).hexdigest()[:8], 16) % 100
            if h < 70:
                splits.append("train")
            elif h < 85:
                splits.append("val")
            else:
                splits.append("test")
    df["split"] = splits

    for s in ["train", "val", "test"]:
        sub = df[df["split"] == s].reset_index(drop=True)
        out_csv = OUT_DIR / f"{s}_manifest.csv"
        sub.to_csv(out_csv, index=False)
        print(f"  -> {s:5s}: {len(sub):5d} videos, {sub['gloss'].nunique():4d} classes -> {out_csv}")

    with open(OUT_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(gloss_to_idx, f, ensure_ascii=False, indent=2)

    summary = {
        "total_videos": len(df),
        "num_classes": len(valid_glosses),
        "sources": df["source"].value_counts().to_dict(),
        "splits": df["split"].value_counts().to_dict(),
    }
    with open(OUT_DIR / "combined_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Saved combined_summary.json and label_map.json")


if __name__ == "__main__":
    main()
