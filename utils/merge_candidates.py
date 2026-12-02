#!/usr/bin/env python3
"""Merge all candidate CSV files for ViSL‑News into a unified pool.
The script:
  * Scans the ViSL‑News folder for known candidate files (search results, exact/decimal matches, improved matches).
  * Loads each CSV, normalises column names, and adds two provenance columns:
      - `source_file` : the original CSV filename that contributed the row.
      - `original_rank` : the rank column from that file (if present, otherwise empty).
  * Concatenates all rows, drops exact duplicate rows (same source_candidate + video_id + source_file).
  * Writes the combined dataset to `htv_unified_candidates.csv`.
The output will be used later for scoring and confidence assessment.
"""

import pathlib, csv, sys
import pandas as pd

BASE = pathlib.Path(__file__).resolve().parents[1] / "VSL_Dataset" / "ViSL-News"
OUT = BASE / "htv_unified_candidates.csv"

# Known candidate CSV files (add more here if new ones appear)
CANDIDATE_FILES = [
    "htv_channel_search_all.csv",
    "htv_channel_search_top5.csv",
    "htv_channel_search_videos_only.csv",
    "htv_channel_search_videos_top5.csv",
    "htv_youtube_search_raw.csv",
    "htv_youtube_search_results.csv",
    "htv_exact_matches.csv",
    "htv_decimal_matches.csv",
    "htv_improved_exact_matches.csv",
]

frames = []
for fname in CANDIDATE_FILES:
    path = BASE / fname
    if not path.exists():
        print(f"[merge] WARNING: {fname} not found – skipping", file=sys.stderr)
        continue
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as e:
        print(f"[merge] ERROR reading {fname}: {e}", file=sys.stderr)
        continue
    # Standardise column names (lower‑case, strip spaces)
    df.columns = [c.strip().lower() for c in df.columns]
    df["source_file"] = fname
    # Preserve any rank column – many files use `search_rank` or `rank`
    if "search_rank" in df.columns:
        df.rename(columns={"search_rank": "original_rank"}, inplace=True)
    elif "rank" in df.columns:
        df.rename(columns={"rank": "original_rank"}, inplace=True)
    else:
        df["original_rank"] = ""
    frames.append(df)

if not frames:
    print("[merge] No candidate files found – aborting", file=sys.stderr)
    sys.exit(1)

# Concatenate and drop exact duplicates (same source_candidate + video_id + source_file)
combined = pd.concat(frames, ignore_index=True, sort=False)
# Ensure required columns exist for deduplication
for col in ["source_candidate", "video_id"]:
    if col not in combined.columns:
        combined[col] = ""
combined_before = len(combined)
combined = combined.drop_duplicates(subset=["source_candidate", "video_id", "source_file"], keep="first")
print(f"[merge] Loaded {combined_before} rows, reduced to {len(combined)} unique rows after deduplication.")

# Write output
combined.to_csv(OUT, index=False, quoting=csv.QUOTE_ALL)
print(f"Unified candidate pool written to {OUT}")
