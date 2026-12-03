#!/usr/bin/env python3
"""Score and rank candidate video matches for ViSL-News.
Steps:
1. Load the cleaned unified candidate pool (`htv_unified_candidates_clean.csv`).
2. Load `source_candidates.csv` to obtain the original slug and sample count.
3. Normalise both `source_candidate` and candidate `title`:
   - Lower‑case, strip diacritics, remove punctuation, collapse whitespace.
   - Remove common YouTube suffixes like "| HTV TIN TỨC".
4. Compute RapidFuzz similarity metrics (WRatio, token_sort_ratio, token_set_ratio).
5. Verify that the candidate belongs to the HTV channel (`UCZYKmEA2iQOSbyKc6xj5Vfw`).
6. Count how many distinct video IDs were returned for each source_candidate.
7. Assign a confidence level based on:
   * Exact (normalized title equality) → HIGH_CONFIDENCE
   * WRatio >= 90 and channel verified → MEDIUM_CONFIDENCE
   * Token set ratio >= 80 → LOW_CONFIDENCE
   * Otherwise → UNMATCHED
   Ambiguities (multiple video IDs with similar scores) are flagged.
8. Write two outputs:
   * `htv_all_candidates_scored.csv` – every scored row with metrics and provenance.
   * `htv_candidate_provenance.csv` – mapping of (source_candidate, video_id) → list of source files that produced it.
"""

import pathlib, sys, pandas as pd, re, unicodedata
from rapidfuzz import fuzz

BASE = pathlib.Path(__file__).resolve().parents[1] / "VSL_Dataset" / "ViSL-News"
CLEAN = BASE / "htv_unified_candidates_clean.csv"
SOURCE = BASE / "source_candidates.csv"
OUT_SCORED = BASE / "htv_all_candidates_scored.csv"
OUT_PROV = BASE / "htv_candidate_provenance.csv"

HTV_CHANNEL_ID = "UCZYKmEA2iQOSbyKc6xj5Vfw"

def normalize(text: str) -> str:
    # Lower‑case, NFKD strip diacritics, remove punctuation, collapse spaces
    txt = text.lower()
    txt = unicodedata.normalize('NFKD', txt)
    txt = ''.join(c for c in txt if not unicodedata.combining(c))
    txt = re.sub(r"[\|\-_:,;.!?()\[\]{}'\"]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    # Remove common HTV suffixes
    txt = re.sub(r"\bhtv tin tức\b", "", txt)
    txt = re.sub(r"\bhtv tin t\u1EE9c\b", "", txt)
    return txt

# Load data
candidates = pd.read_csv(CLEAN, dtype=str, keep_default_na=False)
source = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)

# Ensure required columns
for col in ["source_candidate", "video_id", "title", "channel", "channel_id", "source_file", "original_rank"]:
    if col not in candidates.columns:
        candidates[col] = ""

# Normalise columns for scoring
candidates["norm_source"] = candidates["source_candidate"].apply(normalize)
# Use title column – many CSVs name it differently, fallback to 'video_title' or 'title'
if "title" not in candidates.columns:
    candidates["title"] = ""
if "video_title" in candidates.columns:
    candidates["title"] = candidates["video_title"]

candidates["norm_title"] = candidates["title"].apply(normalize)

# Compute similarity metrics
candidates["w_ratio"] = candidates.apply(lambda row: fuzz.WRatio(row["norm_source"], row["norm_title"]), axis=1)
candidates["token_sort"] = candidates.apply(lambda row: fuzz.token_sort_ratio(row["norm_source"], row["norm_title"]), axis=1)
candidates["token_set"] = candidates.apply(lambda row: fuzz.token_set_ratio(row["norm_source"], row["norm_title"]), axis=1)

# Channel verification flag
candidates["channel_verified"] = candidates["channel_id"] == HTV_CHANNEL_ID

# Candidate count per source_candidate
candidate_counts = candidates.groupby("source_candidate")["video_id"].nunique().rename("candidate_count")
candidates = candidates.merge(candidate_counts, on="source_candidate", how="left")

# Confidence assignment
def assign_confidence(row):
    if not row["channel_verified"]:
        return "UNMATCHED"
    if row["norm_source"] == row["norm_title"]:
        return "HIGH_CONFIDENCE"
    if row["w_ratio"] >= 90:
        return "MEDIUM_CONFIDENCE"
    if row["token_set"] >= 80:
        return "LOW_CONFIDENCE"
    return "UNMATCHED"

candidates["confidence"] = candidates.apply(assign_confidence, axis=1)

# Ambiguity flag – multiple video_ids with same top score for a source
# Determine best score per source_candidate
best_score = candidates.groupby("source_candidate")["w_ratio"].transform('max')
candidates["is_top"] = candidates["w_ratio"] == best_score
candidates["is_ambiguous"] = candidates.groupby("source_candidate")["is_top"].transform('sum') > 1

# Write scored CSV (all rows)
cols_to_keep = [
    "source_candidate", "video_id", "title", "channel", "channel_id",
    "source_file", "original_rank", "w_ratio", "token_sort", "token_set",
    "channel_verified", "candidate_count", "confidence", "is_ambiguous"
]

candidates[cols_to_keep].to_csv(OUT_SCORED, index=False, quoting=1)
print(f"Scored candidates written to {OUT_SCORED}")

# Build provenance table: for each (source_candidate, video_id) list source files
prov = candidates.groupby(["source_candidate", "video_id"])["source_file"].apply(lambda lst: ";".join(sorted(set(lst)))).reset_index()
prov.to_csv(OUT_PROV, index=False, quoting=1)
print(f"Provenance table written to {OUT_PROV}")
