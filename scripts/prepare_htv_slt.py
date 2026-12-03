#!/usr/bin/env python3
"""Build a source-video-disjoint manifest for the ViSL-News HTV sources."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "VSL_Dataset" / "ViSL-News"


def source_split(video_id: str) -> str:
    """Assign every sentence from a source video to the same deterministic split."""
    bucket = int.from_bytes(
        hashlib.sha256(video_id.encode("utf-8")).digest()[:8], "big"
    ) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def build_manifest(
    metadata_path: Path,
    source_manifest_path: Path,
    source_root: Path,
    min_bytes: int = 10_000,
) -> tuple[list[dict[str, str]], Counter[str]]:
    with metadata_path.open(encoding="utf-8-sig", newline="") as stream:
        metadata = list(csv.DictReader(stream))
    with source_manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        source_rows = list(csv.DictReader(stream))

    source_ids: dict[str, set[str]] = {}
    for row in source_rows:
        source_ids.setdefault(row["source_candidate"], set()).add(row["video_id"])
    conflicts = [key for key, values in source_ids.items() if len(values) != 1]
    if conflicts:
        raise ValueError(f"Conflicting source mappings for {len(conflicts)} candidates")
    source_to_video = {key: next(iter(values)) for key, values in source_ids.items()}

    output: list[dict[str, str]] = []
    skipped: Counter[str] = Counter()
    valid_video_cache: dict[str, bool] = {}
    source_duration_cache: dict[str, float | None] = {}
    for row in metadata:
        video_id = source_to_video.get(row["source_candidate"])
        if not video_id:
            skipped["no_source_mapping"] += 1
            continue
        path = source_root / f"{video_id}.mp4"
        if video_id not in valid_video_cache:
            valid_video_cache[video_id] = path.is_file() and path.stat().st_size >= min_bytes
        if not valid_video_cache[video_id]:
            skipped["source_video_missing_or_small"] += 1
            continue
        if video_id not in source_duration_cache:
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            source_duration_cache[video_id] = (
                frame_count / fps if cap.isOpened() and fps > 0 else None
            )
            cap.release()
        try:
            start, end = float(row["start"]), float(row["end"])
        except (TypeError, ValueError):
            skipped["invalid_timestamp"] += 1
            continue
        text = row["text"].strip()
        if start < 0 or end <= start or not text:
            skipped["invalid_timestamp_or_empty_text"] += 1
            continue
        duration = source_duration_cache[video_id]
        if duration is None or end > duration:
            skipped["timestamp_outside_source_video"] += 1
            continue
        output.append({
            "sample_id": row["file_id"],
            "source_candidate": row["source_candidate"],
            "video_id": video_id,
            "video_path": str(path.resolve()),
            "start": f"{start:.3f}",
            "end": f"{end:.3f}",
            "text": text,
            "signer_id": row["signer_id"],
            "split": source_split(video_id),
            "roi": "lower_left_25pct_width_40pct_height",
        })
    return output, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "htv_slt" / "source_disjoint_manifest.csv",
    )
    parser.add_argument("--min-bytes", type=int, default=10_000)
    args = parser.parse_args()

    manifest, skipped = build_manifest(
        DATASET_ROOT / "all_metadata.csv",
        DATASET_ROOT / "htv_verified_source_manifest.csv",
        DATASET_ROOT / "htv_sources",
        min_bytes=args.min_bytes,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(manifest[0]) if manifest else []
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(manifest)

    counts = Counter(row["split"] for row in manifest)
    groups = {split: len({row["video_id"] for row in manifest if row["split"] == split})
              for split in ("train", "validation", "test")}
    print(f"Wrote {len(manifest)} samples to {args.output}")
    print(f"Samples by split: {dict(counts)}")
    print(f"Source videos by split: {groups}")
    print(f"Skipped: {dict(skipped)}")


if __name__ == "__main__":
    main()
