#!/usr/bin/env python3
"""Reproducible audit of local VSL datasets and processed manifests."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "VSL_Dataset"
OUT = ROOT / "reports" / "dataset_audit.json"


def count_files(path: Path, suffixes):
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)


def dataset_row(name: str):
    path = DATA / name
    videos = count_files(path, {".mp4", ".avi", ".mov", ".mkv", ".webm"})
    images = count_files(path, {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    skeletons = count_files(path, {".npz", ".npy", ".parquet"})
    license_status = "unknown"
    license_file = path / "LICENSE"
    readme = path / "README.md"
    if license_file.exists():
        license_status = "license_file"
    elif readme.exists():
        text = readme.read_text(encoding="utf-8", errors="ignore").lower()
        if "license: mit" in text:
            license_status = "MIT"
        elif "license" in text:
            license_status = "readme_mentions_license"
    return {
        "dataset": name,
        "path": str(path.relative_to(ROOT)),
        "videos": videos,
        "images": images,
        "skeleton_or_keypoint_files": skeletons,
        "license_status": license_status,
        "readme": str(readme.relative_to(ROOT)) if readme.exists() else None,
    }


def main():
    names = [
        "VieSign-10K", "SignConnect", "Multi-VSL-front-skeleton",
        "TriViS-MediaPipe", "VOYA_VSL", "VSL-25K", "VSL-v2",
        "ViSL-News", "ViSignLanguage-Video", "Parallel-Corpus-Vie-VSL",
        "VSL-HamNoSys", "VSL400",
    ]
    rows = [dataset_row(name) for name in names]

    viesign = pd.read_csv(ROOT / "data" / "processed" / "islr_manifest.csv")
    signconnect = pd.read_csv(DATA / "SignConnect" / "Text" / "label.csv")
    vie_labels = set(viesign["gloss_sequence"].astype(str).str.strip().str.lower())
    sign_labels = set(signconnect["LABEL"].astype(str).str.strip().str.lower())

    rows.append({
        "dataset": "SignConnect_vie_sign_overlap",
        "labels": len(sign_labels),
        "overlapping_420_class_labels": len(sign_labels & vie_labels),
        "isolated_sign": "Likely mostly isolated/short phrases; requires visual audit",
        "usable_adapter": True,
    })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT.with_suffix(".csv"), index=False)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
