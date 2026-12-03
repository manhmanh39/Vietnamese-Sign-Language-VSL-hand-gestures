#!/usr/bin/env python3
"""Detect duplicate video IDs across source candidates.
Creates `htv_duplicate_video_ids.csv` with columns:
- video_id
- video_url
- channel_id
- source_candidates (semicolon‑separated list)
- provenance_files (semicolon‑separated list of CSVs that produced each mapping)
"""

import pathlib, pandas as pd, sys

BASE = pathlib.Path(__file__).resolve().parents[1] / "VSL_Dataset" / "ViSL-News"
SCORED = BASE / "htv_all_candidates_scored.csv"
OUT = BASE / "htv_duplicate_video_ids.csv"

# Load scored candidates (only those with a video_id)
df = pd.read_csv(SCORED, dtype=str, keep_default_na=False)
# Keep only rows with a video_id (exclude UNMATCHED rows where video_id may be empty)
df = df[df["video_id"].str.strip().astype(bool)]

# Group by video_id
agg = df.groupby("video_id").agg({
    "source_candidate": lambda lst: ";".join(sorted(set(lst))),
    "source_file": lambda lst: ";".join(sorted(set(lst))),
    "channel_id": "first",
    "video_id": "first",
}).reset_index(drop=True)

# Identify duplicates (video_id linked to ≥2 source candidates)
agg["candidate_count"] = agg["source_candidate"].apply(lambda x: len(x.split(";")))
duplicates = agg[agg["candidate_count"] > 1].copy()

def build_url(vid):
    return f"https://www.youtube.com/watch?v={vid}"

duplicates["video_url"] = duplicates["video_id"].apply(build_url)

# Reorder columns
duplicates = duplicates[["video_id", "video_url", "channel_id", "source_candidate", "source_file", "candidate_count"]]

duplicates.to_csv(OUT, index=False, quoting=1)
print(f"Duplicate video report written to {OUT} ({len(duplicates)} entries)")
