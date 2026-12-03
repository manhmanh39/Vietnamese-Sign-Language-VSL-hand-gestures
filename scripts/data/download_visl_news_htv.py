#!/usr/bin/env python3
"""Download the verified HTV Tin Tức source videos for ViSL-News.

Only title mappings that were verified as exact matches are used.  The script
is resumable: a valid existing MP4 is never fetched again.  It intentionally
does not use the 150 unmatched source titles, so an uncertain YouTube result
can never silently contaminate the dataset.

Examples
--------
# Test the pipeline with two source videos.
python3 -m scripts.data.download_visl_news_htv --limit 2

# Continue or perform the complete verified download.
python3 -m scripts.data.download_visl_news_htv --workers 2
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("VSL_Dataset/ViSL-News")
META = ROOT / "all_metadata.csv"
EXACT = ROOT / "htv_exact_matches.csv"
DECIMAL = ROOT / "htv_decimal_matches.csv"
NEW_VERIFIED = ROOT / "htv_new_verified_matches.csv"
VI_TITLE_VERIFIED = ROOT / "htv_vi_title_resolved.csv"
SEMANTIC_VERIFIED = ROOT / "htv_semantic_verified_matches.csv"
DOWNLOAD_DIR = ROOT / "htv_sources"
MANIFEST = ROOT / "htv_verified_source_manifest.csv"
LOG = ROOT / "htv_download_log.csv"
CONFLICTS = ROOT / "htv_mapping_conflicts.csv"


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def probe(path: Path) -> float | None:
    """Return duration for a playable video, or None when validation fails."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            capture_output=True, text=True, timeout=60, check=False,
        )
        duration = float(result.stdout.strip())
        return duration if result.returncode == 0 and duration > 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_manifest() -> list[dict[str, str]]:
    """Join exact YouTube matches with every ViSL-News clip they cover."""
    matches: dict[str, dict[str, str]] = {}
    conflicts: list[dict[str, str]] = []
    for path in (EXACT, DECIMAL, NEW_VERIFIED, VI_TITLE_VERIFIED, SEMANTIC_VERIFIED):
        for row in read_csv(path):
            source = row["source_candidate"].strip()
            candidate = {
                "video_id": row["video_id"].strip(),
                "url": row["url"].strip(),
                "match_kind": (
                    "exact" if path == EXACT else
                    "decimal_normalized_exact" if path == DECIMAL else
                    "live_verified_historical_exact" if path == NEW_VERIFIED else
                    "direct_vietnamese_title_exact" if path == VI_TITLE_VERIFIED else
                    "semantic_translation_verified"
                ),
            }
            previous = matches.get(source)
            if previous and previous["video_id"] != candidate["video_id"]:
                # Identical titles can be re-uploaded by the channel.  Without
                # a content-level check we cannot safely select either one.
                # Exclude the source and leave an explicit review record.
                conflicts.append({
                    "source_candidate": source,
                    "first_video_id": previous["video_id"],
                    "second_video_id": candidate["video_id"],
                    "first_url": previous["url"],
                    "second_url": candidate["url"],
                })
                matches.pop(source, None)
            elif source not in {item["source_candidate"] for item in conflicts}:
                matches[source] = candidate

    clips: dict[str, list[dict[str, str]]] = {}
    for row in read_csv(META):
        clips.setdefault(row["source_candidate"].strip(), []).append(row)

    entries = []
    for source, matched in matches.items():
        source_clips = clips.get(source, [])
        if not source_clips:
            continue
        entries.append({
            "source_candidate": source,
            **matched,
            "clip_count": str(len(source_clips)),
            "clip_duration_sec": f"{sum(float(r['duration']) for r in source_clips):.3f}",
            "output_path": str(DOWNLOAD_DIR / f"{matched['video_id']}.mp4"),
        })

    entries.sort(key=lambda row: row["source_candidate"])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    if conflicts:
        with CONFLICTS.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(conflicts[0]))
            writer.writeheader()
            writer.writerows(conflicts)
    return entries


def download(entry: dict[str, str], height: int, min_free_gb: float) -> dict[str, str]:
    target = Path(entry["output_path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    duration = probe(target) if target.exists() else None
    if duration:
        return {**entry, "status": "already_present", "duration_sec": f"{duration:.3f}", "error": ""}
    available_gb = shutil.disk_usage(target.parent).free / (1024 ** 3)
    if available_gb < min_free_gb:
        return {
            **entry, "status": "skipped_low_disk", "duration_sec": "",
            "error": f"{available_gb:.2f} GiB free; safety reserve is {min_free_gb:.2f} GiB",
        }

    # yt-dlp writes to a separate partial file, so a cancelled download never
    # masquerades as a finished source on the next run.
    template = str(target.with_suffix(".%(ext)s"))
    command = [
        sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-warnings",
        "--retries", "5", "--fragment-retries", "5", "--file-access-retries", "3",
        "--socket-timeout", "30", "--merge-output-format", "mp4",
        "--format", f"bestvideo[height<={height}][ext=mp4]+bestaudio[ext=m4a]/best[height<={height}][ext=mp4]/best[height<={height}]",
        "--output", template, entry["url"],
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
        duration = probe(target)
        if result.returncode or not duration:
            detail = (result.stderr or result.stdout or "yt-dlp failed").strip().replace("\n", " ")[-1200:]
            return {**entry, "status": "failed", "duration_sec": "", "error": detail}
        return {**entry, "status": "downloaded", "duration_sec": f"{duration:.3f}", "error": ""}
    except subprocess.TimeoutExpired:
        return {**entry, "status": "failed", "duration_sec": "", "error": "timed out after 1800 seconds"}


def append_log(rows: list[dict[str, str]]) -> None:
    fields = ["timestamp", *list(rows[0])]
    new_file = not LOG.exists()
    with LOG.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow({"timestamp": timestamp(), **row})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="Number of verified source videos to process (0 = all).")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent downloads (default: 2).")
    parser.add_argument("--height", type=int, default=480, help="Maximum source-video height (default: 480).")
    parser.add_argument("--min-free-gb", type=float, default=8.0, help="Stop new downloads below this free-space reserve (default: 8).")
    args = parser.parse_args()
    if args.limit < 0 or args.workers < 1 or args.height < 144 or args.min_free_gb < 1:
        parser.error("--limit >= 0, --workers >= 1, --height >= 144, and --min-free-gb >= 1 are required")

    entries = build_manifest()
    if args.limit:
        entries = entries[:args.limit]
    print(f"Verified sources to process: {len(entries)}; output: {DOWNLOAD_DIR}", flush=True)
    print(f"Mapping manifest: {MANIFEST}", flush=True)

    results: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, entry, args.height, args.min_free_gb): entry for entry in entries}
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            results.append(row)
            print(f"[{index}/{len(entries)}] {row['status']}: {row['video_id']} ({row['source_candidate']})", flush=True)

    append_log(results)
    counts: dict[str, int] = {}
    for row in results:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print("Summary:", ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    print(f"Log: {LOG}")


if __name__ == "__main__":
    main()
