#!/usr/bin/env python3
"""Find and safely resolve missing ViSL-News ↔ HTV Tin Tức YouTube links.

The output is deliberately split into automatic matches and review candidates.
Only an exact normalized title match from HTV Tin Tức is promoted automatically.
"""

from __future__ import annotations

import csv
from difflib import SequenceMatcher
import re
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from yt_dlp import YoutubeDL


ROOT = Path("VSL_Dataset/ViSL-News")
HTV_CHANNEL_ID = "UCZYKmEA2iQOSbyKc6xj5Vfw"


def ratio(left: str, right: str) -> float:
    return 100 * SequenceMatcher(None, left, right).ratio()


def token_sort_ratio(left: str, right: str) -> float:
    return ratio(" ".join(sorted(left.split())), " ".join(sorted(right.split())))


def token_set_ratio(left: str, right: str) -> float:
    common = set(left.split()) & set(right.split())
    return ratio(" ".join(sorted(common)), " ".join(sorted(set(right.split()))))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFD", str(value).lower().replace("đ", "d"))
    value = "".join(char for char in value if unicodedata.category(char) != "Mn")
    # The source slugs drop decimal punctuation (e.g. 8,5 becomes 85).
    value = re.sub(r"(?<=\d)[,.](?=\d)", "", value)
    return " ".join(re.findall(r"[a-z0-9]+", value))


def missing_sources() -> list[str]:
    all_sources = {row["source_candidate"].strip() for row in read_rows(ROOT / "all_metadata.csv")}
    known = set()
    for filename in ("htv_exact_matches.csv", "htv_decimal_matches.csv", "htv_mapping_conflicts.csv"):
        known.update(row["source_candidate"].strip() for row in read_rows(ROOT / filename))
    return sorted(all_sources - known)


def search(source: str) -> list[dict[str, str | float | bool]]:
    options = {
        "quiet": True, "no_warnings": True, "skip_download": True,
        "extract_flat": True, "socket_timeout": 30, "retries": 2,
    }
    query = f"ytsearch10:{source.replace('-', ' ')} HTV Tin Tức"
    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(query, download=False) or {}
    source_norm = normalize(source)
    rows = []
    for rank, entry in enumerate(info.get("entries") or [], 1):
        if not entry or not entry.get("id"):
            continue
        channel_id = str(entry.get("channel_id") or entry.get("uploader_id") or "")
        channel = str(entry.get("channel") or entry.get("uploader") or "")
        title = str(entry.get("title") or "")
        title_norm = normalize(title)
        is_htv = channel_id == HTV_CHANNEL_ID or normalize(channel) == "htv tin tuc"
        rows.append({
            "source_candidate": source, "search_rank": rank, "video_id": entry["id"],
            "url": f"https://www.youtube.com/watch?v={entry['id']}",
            "title": title, "channel": channel, "channel_id": channel_id,
            "is_htv_channel": is_htv, "source_norm": source_norm, "title_norm": title_norm,
            "ratio": round(ratio(source_norm, title_norm), 3),
            "token_sort": round(token_sort_ratio(source_norm, title_norm), 3),
            "token_set": round(token_set_ratio(source_norm, title_norm), 3),
            "exact_normalized": source_norm == title_norm,
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    sources = missing_sources()
    print(f"Searching {len(sources)} currently unresolved source titles", flush=True)
    raw, failures = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(search, source): source for source in sources}
        for done, future in enumerate(as_completed(futures), 1):
            source = futures[future]
            try:
                rows = future.result()
                raw.extend(rows)
                print(f"[{done}/{len(sources)}] {source}: {len(rows)} results", flush=True)
            except Exception as exc:
                failures.append({"source_candidate": source, "error": str(exc)})
                print(f"[{done}/{len(sources)}] {source}: ERROR {exc}", flush=True)

    raw.sort(key=lambda row: (row["source_candidate"], row["search_rank"]))
    automatic = [row for row in raw if row["is_htv_channel"] and row["exact_normalized"]]
    # YouTube sometimes localizes an existing Vietnamese HTV title into English.
    # Reconcile it with the historical channel scan, but require that the same
    # video ID was just verified from the official channel in this live search.
    live_htv = {
        (row["source_candidate"], row["video_id"]): row
        for row in raw if row["is_htv_channel"]
    }
    for previous in read_rows(ROOT / "htv_all_candidates_scored.csv"):
        source = previous.get("source_candidate", "").strip()
        video_id = previous.get("video_id", "").strip()
        if (
            source not in sources
            or str(previous.get("channel_verified", "")).lower() != "true"
            or normalize(previous.get("title", "")) != normalize(source)
            or (source, video_id) not in live_htv
        ):
            continue
        row = dict(live_htv[(source, video_id)])
        row["historical_title"] = previous["title"]
        row["match_evidence"] = "historical_exact_title + live_HTV_video_id"
        automatic.append(row)
    # Avoid automatically choosing duplicated/re-uploaded titles.
    counts = {}
    for row in automatic:
        counts[row["source_candidate"]] = counts.get(row["source_candidate"], 0) + 1
    automatic = [row for row in automatic if counts[row["source_candidate"]] == 1]
    accepted_sources = {row["source_candidate"] for row in automatic}
    review = [row for row in raw if row["source_candidate"] not in accepted_sources and row["is_htv_channel"]]
    write_csv(ROOT / "htv_missing_search_raw.csv", raw)
    write_csv(ROOT / "htv_auto_resolved_matches.csv", automatic)
    write_csv(ROOT / "htv_missing_review_candidates.csv", review)
    write_csv(ROOT / "htv_missing_search_errors.csv", failures)
    print(f"Automatic exact matches: {len(automatic)}", flush=True)
    print(f"Need review/no exact result: {len(sources) - len(accepted_sources)}", flush=True)


if __name__ == "__main__":
    main()
