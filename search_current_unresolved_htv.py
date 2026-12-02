#!/usr/bin/env python3
"""Broader YouTube re-search for the current unresolved ViSL-News sources."""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from yt_dlp import YoutubeDL


ROOT = Path("VSL_Dataset/ViSL-News")
CHANNEL_ID = "UCZYKmEA2iQOSbyKc6xj5Vfw"


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def search(source: str) -> list[dict[str, str | int | bool]]:
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "extract_flat": True, "socket_timeout": 30, "retries": 2}
    with YoutubeDL(opts) as ydl:
        result = ydl.extract_info(f"ytsearch20:{source.replace('-', ' ')} HTV Tin Tức", download=False) or {}
    rows = []
    for rank, item in enumerate(result.get("entries") or [], 1):
        if not item or not item.get("id"):
            continue
        channel_id = str(item.get("channel_id") or item.get("uploader_id") or "")
        channel = str(item.get("channel") or item.get("uploader") or "")
        is_htv = channel_id == CHANNEL_ID or channel.casefold() == "htv tin tức"
        rows.append({
            "source_candidate": source, "search_rank": rank, "video_id": item["id"],
            "title": item.get("title") or "", "channel": channel, "channel_id": channel_id,
            "url": f"https://www.youtube.com/watch?v={item['id']}", "is_htv_channel": is_htv,
        })
    return rows


def main() -> None:
    sources = [row["source_candidate"] for row in read(ROOT / "htv_unresolved_sources.csv")]
    found, errors = [], []
    print(f"Re-searching {len(sources)} unresolved source titles", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(search, source): source for source in sources}
        for index, future in enumerate(as_completed(futures), 1):
            source = futures[future]
            try:
                rows = future.result()
                found.extend(rows)
                print(f"[{index}/{len(sources)}] {source}: {sum(r['is_htv_channel'] for r in rows)} HTV results", flush=True)
            except Exception as exc:
                errors.append({"source_candidate": source, "error": str(exc)})
                print(f"[{index}/{len(sources)}] {source}: ERROR {exc}", flush=True)
    found.sort(key=lambda row: (row["source_candidate"], row["search_rank"]))
    for filename, data in (("htv_unresolved_retry_raw.csv", found), ("htv_unresolved_retry_errors.csv", errors)):
        if data:
            with (ROOT / filename).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(data[0]))
                writer.writeheader(); writer.writerows(data)
    print(f"HTV candidates: {sum(r['is_htv_channel'] for r in found)}", flush=True)
    print(f"Sources with an HTV candidate: {len({r['source_candidate'] for r in found if r['is_htv_channel']})}", flush=True)


if __name__ == "__main__":
    main()
