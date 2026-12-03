#!/usr/bin/env python3
"""Update ViSL-News manifest with newly matched HTV sources, download videos, and cut clips."""

from __future__ import annotations

import csv
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from yt_dlp import YoutubeDL

ROOT = Path(__file__).resolve().parents[2] / "VSL_Dataset" / "ViSL-News"
SOURCES_DIR = ROOT / "htv_sources"
MANIFEST_PATH = ROOT / "htv_verified_source_manifest.csv"
METADATA_PATH = ROOT / "all_metadata.csv"

# 1 source dropped as requested:
# thu-truong-ngoai-giao-trung-quoc-va-trieu-tien-gap-nhau-nhan-ki-niem-75-nam-quan-he-hai-nuoc
MANUAL_MATCHES = {
    "anh-trung-phat-2-cong-ty-dau-mo-lon-nhat-cua-nga": "zqXscAs-WRQ",
    "anh-va-tho-nhi-ky-ky-thoa-thuan-mua-ban-may-bay-eurofighter": "QlzirZqm3RM",
    "bulgari-chan-bat-hon-400kg-heroin-tri-gia-85-trieu-euro": "97ulwJhGYZs",
    "tap-doan-tcc-viet-nam-cung-sabeco-va-cac-cong-ty-thanh-vien-dong-gop-3-6-ty-dong-ho-tro-bao-lu": "vJMXiKpUxqI",
    "suoi-tien-to-chuc-nhieu-su-kien-dac-sac-nh-n-dip-tet-giap-thin-2024": "xYf_MIgvAKU",
    "du-an-fresia-riverside-cung-ung-1-153-can-ho-gia-tu-17-ty-dong": "mJBNEHtA2hg",
    "my-giao-2-nguoi-con-song-trong-vu-ban-tau-cho-ma-tuycho-ecuador-va-colombia": "JOVXTy7qL70",
    "niem-yet-va-chinh-thuc-giao-dich-hon-231-co-phieu-chung-khoan-tcbs": "Q_qEGfQeBRs",
}


def update_manifest() -> dict[str, str]:
    """Merge verified manifest with newly found HTV matches. Returns {source_candidate: video_id}."""
    with MANIFEST_PATH.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    source_to_vid = {r["source_candidate"]: r["video_id"] for r in rows}

    # Add manual matches
    new_entries: dict[str, tuple[str, str]] = {}
    for src, vid in MANUAL_MATCHES.items():
        if src not in source_to_vid:
            new_entries[src] = (vid, "manual_verified")

    # Add best HTV match from htv_channel_search_21.csv
    ch21_path = ROOT / "htv_channel_search_21.csv"
    if ch21_path.exists():
        with ch21_path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                src = r["source_candidate"]
                if src not in source_to_vid and src not in new_entries and r.get("video_id"):
                    new_entries[src] = (r["video_id"], "channel_search_21")

    # Add best HTV match from htv_unresolved_retry_raw.csv
    retry_path = ROOT / "htv_unresolved_retry_raw.csv"
    if retry_path.exists():
        with retry_path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                src = r["source_candidate"]
                if (
                    r.get("is_htv_channel") == "True"
                    and src not in source_to_vid
                    and src not in new_entries
                    and r.get("video_id")
                ):
                    new_entries[src] = (r["video_id"], "unresolved_retry")

    if new_entries:
        # Compute clip_count and clip_duration_sec from all_metadata.csv
        clip_stats: dict[str, list[float]] = defaultdict(list)
        with METADATA_PATH.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                clip_stats[r["source_candidate"]].append(float(r["duration"]))

        for src, (vid, kind) in sorted(new_entries.items()):
            durs = clip_stats.get(src, [])
            rows.append({
                "source_candidate": src,
                "video_id": vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "match_kind": kind,
                "clip_count": str(len(durs)),
                "clip_duration_sec": f"{sum(durs):.3f}",
                "output_path": f"VSL_Dataset/ViSL-News/htv_sources/{vid}.mp4",
            })
            source_to_vid[src] = vid

        fieldnames = [
            "source_candidate", "video_id", "url", "match_kind",
            "clip_count", "clip_duration_sec", "output_path",
        ]
        with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Updated manifest: added {len(new_entries)} sources -> total {len(rows)} sources")
    else:
        print(f"Manifest already up to date: {len(rows)} sources")

    return source_to_vid


def download_video(video_id: str) -> tuple[str, bool, str]:
    out_path = SOURCES_DIR / f"{video_id}.mp4"
    if out_path.exists() and out_path.stat().st_size > 10_000:
        return video_id, True, "exists"

    opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": str(SOURCES_DIR / f"{video_id}.%(ext)s"),
        "socket_timeout": 30,
        "retries": 3,
    }
    try:
        with YoutubeDL(opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
        if out_path.exists() and out_path.stat().st_size > 0:
            return video_id, True, "downloaded"
        return video_id, False, "empty_or_missing"
    except Exception as exc:
        return video_id, False, str(exc)[:120]


def cut_clip(row: dict[str, str], video_id: str) -> tuple[str, bool]:
    src_video = SOURCES_DIR / f"{video_id}.mp4"
    if not src_video.exists():
        return row["file_id"], False

    split_dir = "val" if row["split"] == "validation" else row["split"]
    out_dir = ROOT / split_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_clip = out_dir / f"{row['file_id']}.mp4"
    if out_clip.exists() and out_clip.stat().st_size > 1000:
        return row["file_id"], True

    start = float(row["start"])
    end = float(row["end"])
    duration = max(0.1, end - start)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}",
        "-i", str(src_video),
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-movflags", "+faststart",
        str(out_clip),
    ]
    res = subprocess.run(cmd, capture_output=True)
    return row["file_id"], res.returncode == 0 and out_clip.exists()


def main() -> None:
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    source_to_vid = update_manifest()

    unique_vids = sorted(set(source_to_vid.values()))
    already = sum(1 for v in unique_vids if (SOURCES_DIR / f"{v}.mp4").exists())
    print(f"Unique HTV videos needed: {len(unique_vids)} (already downloaded: {already})")

    pending_vids = [v for v in unique_vids if not (SOURCES_DIR / f"{v}.mp4").exists()]
    if pending_vids:
        print(f"Downloading {len(pending_vids)} videos with 6 workers...")
        ok, fail = 0, 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(download_video, v): v for v in pending_vids}
            for i, fut in enumerate(as_completed(futs), 1):
                vid, success, msg = fut.result()
                if success:
                    ok += 1
                else:
                    fail += 1
                if i % 50 == 0 or i == len(pending_vids):
                    print(f"  Download progress: {i}/{len(pending_vids)} (ok={ok}, fail={fail})", flush=True)

    with METADATA_PATH.open(encoding="utf-8-sig", newline="") as f:
        clips = [r for r in csv.DictReader(f) if r["source_candidate"] in source_to_vid]

    print(f"Cutting {len(clips)} clips with 8 workers...")
    cut_ok, cut_fail = 0, 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(cut_clip, r, source_to_vid[r["source_candidate"]]) for r in clips]
        for i, fut in enumerate(as_completed(futs), 1):
            _, success = fut.result()
            if success:
                cut_ok += 1
            else:
                cut_fail += 1
            if i % 500 == 0 or i == len(clips):
                print(f"  Cut progress: {i}/{len(clips)} (ok={cut_ok}, fail={cut_fail})", flush=True)

    print("Done ViSL-News preparation!")


if __name__ == "__main__":
    main()
