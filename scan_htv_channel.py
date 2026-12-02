
from pathlib import Path
import re

import pandas as pd
import yt_dlp
from rapidfuzz import fuzz, process
from unidecode import unidecode

ROOT = Path("VSL_Dataset/ViSL-News")
CHANNEL = "https://www.youtube.com/@HTVTinT%E1%BB%A9c"

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

TABS = ["videos", "shorts", "streams"]

opts = {
    "extract_flat": "in_playlist",
    "skip_download": True,
    "ignoreerrors": True,
    "quiet": True,
    "no_warnings": True,
}

# --------------------------------------------------
# 2. Recursively extract video entries
# --------------------------------------------------

def walk_entries(info):
    """Recursively traverse playlist/channel entries."""
    if not isinstance(info, dict):
        return

    entries = info.get("entries")

    if entries is not None:
        for entry in entries:
            if entry:
                yield from walk_entries(entry)
        return

    video_id = info.get("id")
    title = info.get("title")

    if video_id and title:
        yield {
            "video_id": video_id,
            "title": title,
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "upload_date": info.get("upload_date"),
            "duration": info.get("duration"),
        }


# --------------------------------------------------
# 3. Scan channel tabs
# --------------------------------------------------

videos = {}

with yt_dlp.YoutubeDL(opts) as ydl:
    for tab in TABS:
        tab_url = f"{CHANNEL}/{tab}"

        print(f"\nScanning: {tab_url}")

        try:
            info = ydl.extract_info(tab_url, download=False)

            if not info:
                print(f"Could not retrieve {tab}")
                continue

            count_before = len(videos)

            for video in walk_entries(info):
                videos[video["video_id"]] = video

            count_after = len(videos)

            print(
                f"{tab}: "
                f"{count_after - count_before} new videos, "
                f"{count_after} unique videos total"
            )

        except Exception as e:
            print(f"Error scanning {tab}: {e}")


video_df = pd.DataFrame(videos.values())

if video_df.empty:
    raise RuntimeError(
        "No videos retrieved. Check channel URL and yt-dlp output."
    )

video_df = video_df.drop_duplicates(subset="video_id")

video_df.to_csv(
    ROOT / "htv_channel_videos.csv",
    index=False
)

print("\n========== SCAN SUMMARY ==========")
print("Unique videos:", len(video_df))
print("Videos with upload_date:", video_df["upload_date"].notna().sum())
print("Videos with duration:", video_df["duration"].notna().sum())


# --------------------------------------------------
# 4. Normalize titles
# --------------------------------------------------

def normalize(text):
    text = unidecode(str(text)).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


source_df = pd.read_csv(ROOT / "source_candidates.csv")

sources = (
    source_df["source_candidate"]
    .dropna()
    .astype(str)
    .unique()
)

video_df["normalized_title"] = (
    video_df["title"]
    .fillna("")
    .map(normalize)
)

titles = video_df["normalized_title"].tolist()
records = video_df.to_dict("records")


# --------------------------------------------------
# 5. Match source candidates against channel archive
# --------------------------------------------------

matches = []

for i, source in enumerate(sources, 1):
    query = normalize(source)

    candidates = process.extract(
        query,
        titles,
        scorer=fuzz.WRatio,
        limit=5,
        score_cutoff=40,
    )

    if not candidates:
        matches.append({
            "source_candidate": source,
            "rank": 1,
            "score": 0,
            "title": None,
            "video_id": None,
            "url": None,
        })

    else:
        for rank, (matched_title, score, idx) in enumerate(
            candidates, 1
        ):
            v = records[idx]

            matches.append({
                "source_candidate": source,
                "rank": rank,
                "score": score,
                "title": v["title"],
                "video_id": v["video_id"],
                "url": v["url"],
            })

    if i % 200 == 0:
        print(f"Matched {i}/{len(sources)}")


# --------------------------------------------------
# 6. Save matching results
# --------------------------------------------------

result = pd.DataFrame(matches)

result.to_csv(
    ROOT / "htv_source_matches.csv",
    index=False
)

best = result[result["rank"] == 1].copy()

# --------------------------------------------------
# 7. Summary
# --------------------------------------------------

print("\n========== MATCHING SUMMARY ==========")
print("Source candidates:", len(sources))
print("Videos scanned:", len(video_df))
print("Best matches:", len(best))
print("Score >= 90:", (best["score"] >= 90).sum())
print(
    "Score 75-89:",
    ((best["score"] >= 75) & (best["score"] < 90)).sum()
)
print("Score < 75:", (best["score"] < 75).sum())
print("No candidate:", (best["score"] == 0).sum())

print("\nSaved:")
print("- htv_channel_videos.csv")
print("- htv_source_matches.csv")
