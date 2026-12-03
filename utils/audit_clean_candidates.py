#!/usr/bin/env python3
"""Audit and clean the unified candidate pool.
- Removes rows with invalid YouTube video IDs (not 11 chars or contains non‑alphanum).
- Ensures required columns exist.
- Normalises column names.
- Writes a cleaned version `htv_unified_candidates_clean.csv`.
"""

import pathlib, sys, pandas as pd, re

BASE = pathlib.Path(__file__).resolve().parents[1] / "VSL_Dataset" / "ViSL-News"
IN = BASE / "htv_unified_candidates.csv"
OUT = BASE / "htv_unified_candidates_clean.csv"

df = pd.read_csv(IN, dtype=str, keep_default_na=False)
# Standardise column names (lowercase, strip)
df.columns = [c.strip().lower() for c in df.columns]

# Ensure required columns are present
required = ["source_candidate", "video_id", "title", "channel", "channel_id"]
for col in required:
    if col not in df.columns:
        df[col] = ""

# Validate video_id format (YouTube IDs are 11 alphanumeric characters, - and _ allowed)
valid_pattern = re.compile(r"^[A-Za-z0-9_-]{11}$")
mask_valid = df["video_id"].apply(lambda x: bool(valid_pattern.match(x)))
invalid_count = (~mask_valid).sum()
if invalid_count:
    print(f"[audit] Removing {invalid_count} rows with invalid video_id", file=sys.stderr)
    df = df[mask_valid]

# Drop exact duplicate rows (same source_candidate, video_id, source_file)
if "source_file" in df.columns:
    before = len(df)
    df = df.drop_duplicates(subset=["source_candidate", "video_id", "source_file"], keep="first")
    print(f"[audit] Deduplication removed {before - len(df)} rows", file=sys.stderr)

# Write cleaned file
df.to_csv(OUT, index=False, quoting=1)  # quote all for safety
print(f"Cleaned candidate pool written to {OUT}")
