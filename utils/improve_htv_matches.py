#!/usr/bin/env python3
"""Improve HTV video‑news matching.
This script attempts to match videos from `htv_channel_videos.csv` to news articles
using simple fuzzy similarity between the video title and article text.
It produces two outputs:
  * `htv_improved_exact_matches.csv` – best match per video (if any).
  * `htv_match_summary.txt` – counts of matched / unmatched videos.

Requirements: the SQLite FTS5 index `visl_news.db` (created earlier) must exist.
"""

import csv
import sqlite3
import os
from pathlib import Path
from difflib import SequenceMatcher
from datetime import datetime

BASE = Path(__file__).resolve().parents[1] / "VSL_Dataset" / "ViSL-News"
DB_PATH = BASE / "visl_news.db"
VIDEOS_CSV = BASE / "htv_channel_videos.csv"
MANIFEST_CSV = BASE / "news_manifest.csv"

OUT_MATCHES = BASE / "htv_improved_exact_matches.csv"
OUT_SUMMARY = BASE / "htv_match_summary.txt"

SIMILARITY_THRESHOLD = 0.6  # adjust as needed

def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def load_videos():
    videos = []
    with open(VIDEOS_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            videos.append({"video_id": row["video_id"], "title": row["title"], "url": row.get("url", "")})
    return videos

def main():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    videos = load_videos()
    matches = []
    unmatched = []

    for v in videos:
        # Simple full‑text query using title keywords (AND between words)
        words = [w for w in v["title"].split() if len(w) > 2]
        if not words:
            unmatched.append(v)
            continue
        # Build a phrase query for FTS5 to avoid column operators.
        # Escape double quotes inside the title and wrap the whole title in quotes.
        safe_title = v["title"].replace('"', '').replace("'", '')
        query = f'"{safe_title}"'
        cur.execute("SELECT article_id, text FROM articles WHERE articles MATCH ? LIMIT 20", (query,))
        candidates = cur.fetchall()
        best = None
        best_score = 0.0
        for aid, text in candidates:
            score = similarity(v["title"], text)
            if score > best_score:
                best_score = score
                best = aid
        if best and best_score >= SIMILARITY_THRESHOLD:
            matches.append({"video_id": v["video_id"], "article_id": best, "score": f"{best_score:.3f}"})
        else:
            unmatched.append(v)

    # Write matches CSV
    with open(OUT_MATCHES, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "article_id", "score"])
        writer.writeheader()
        for m in matches:
            writer.writerow(m)

    # Write summary
    total = len(videos)
    matched = len(matches)
    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write(f"Total videos: {total}\n")
        f.write(f"Matched videos: {matched}\n")
        f.write(f"Unmatched videos: {total - matched}\n")
        f.write("\nUnmatched video IDs (first 20):\n")
        for u in unmatched[:20]:
            f.write(f"{u['video_id']}\t{u['title']}\n")

    conn.close()
    print(f"Improved matches written to {OUT_MATCHES}")
    print(f"Summary written to {OUT_SUMMARY}")

if __name__ == "__main__":
    main()
