#!/usr/bin/env python3
"""Re-read unresolved HTV videos directly with Vietnamese YouTube metadata."""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from yt_dlp import YoutubeDL


ROOT = Path("VSL_Dataset/ViSL-News")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path: Path, data: list[dict[str, str]]) -> None:
    if not data:
        return
    fields = list(dict.fromkeys(key for row in data for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFD", str(value).lower().replace("đ", "d"))
    value = "".join(char for char in value if unicodedata.category(char) != "Mn")
    value = re.sub(r"(?<=\d)[,.](?=\d)", "", value)
    return " ".join(re.findall(r"[a-z0-9]+", value))


def fetch_title(video_id: str) -> tuple[str, str]:
    options = {
        "quiet": True, "no_warnings": True, "skip_download": True,
        "extractor_args": {"youtube": {"lang": ["vi"]}},
        "socket_timeout": 30, "retries": 2,
    }
    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    return video_id, str((info or {}).get("title") or "")


def main() -> None:
    review = rows(ROOT / "htv_missing_review_candidates.csv")
    known_new = {row["source_candidate"] for row in rows(ROOT / "htv_new_verified_matches.csv")}
    review = [row for row in review if row["source_candidate"] not in known_new]
    video_ids = sorted({row["video_id"] for row in review})
    print(f"Refreshing {len(video_ids)} HTV video pages in Vietnamese", flush=True)
    titles, failures = {}, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch_title, video_id): video_id for video_id in video_ids}
        for index, future in enumerate(as_completed(futures), 1):
            video_id = futures[future]
            try:
                _, title = future.result()
                titles[video_id] = title
            except Exception as exc:
                failures.append({"video_id": video_id, "error": str(exc)})
            if index % 25 == 0 or index == len(video_ids):
                print(f"[{index}/{len(video_ids)}] pages read", flush=True)

    enriched = []
    for row in review:
        title_vi = titles.get(row["video_id"], "")
        enriched.append({
            **row, "title_vi": title_vi,
            "exact_vi_title": normalize(row["source_candidate"]) == normalize(title_vi),
        })
    exact_by_source: dict[str, list[dict[str, str]]] = {}
    for row in enriched:
        if row["exact_vi_title"]:
            exact_by_source.setdefault(row["source_candidate"], []).append(row)
    accepted = [items[0] for items in exact_by_source.values() if len(items) == 1]
    write(ROOT / "htv_vi_title_candidates.csv", enriched)
    write(ROOT / "htv_vi_title_resolved.csv", accepted)
    write(ROOT / "htv_vi_title_errors.csv", failures)
    print(f"New exact Vietnamese-title matches: {len(accepted)}", flush=True)
    print(f"Unresolved after direct Vietnamese lookup: {len({r['source_candidate'] for r in review}) - len(accepted)}", flush=True)


if __name__ == "__main__":
    main()
