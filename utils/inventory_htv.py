#!/usr/bin/env python3
"""Generate an inventory of all relevant files in the ViSL‑News dataset.
The script scans the directory, collects:
- file path
- file type (csv, jsonl, txt, py, etc.)
- row count (for line‑based files)
- column names (first line for CSV/TSV, first object keys for JSONL)
- a brief description inferred from the filename
- source coverage note (raw search, verified, matches, etc.)
The output is written to `htv_search_inventory.csv` in the same folder.
"""

import pathlib, csv, json, re, os, sys

BASE = pathlib.Path(__file__).resolve().parents[1] / "VSL_Dataset" / "ViSL-News"
OUT = BASE / "htv_search_inventory.csv"

# Known files and their description hints
DESCRIPTIONS = {
    "source_candidates.csv": "List of normalized source‑candidate slugs (3 084 entries)",
    "htv_channel_search_all.csv": "All raw channel‑scoped YouTube search results (including non‑video entries)",
    "htv_channel_search_top5.csv": "Top‑5 results per source candidate from channel search",
    "htv_channel_search_videos_only.csv": "Channel search filtered to video entries only",
    "htv_channel_search_videos_top5.csv": "Top‑5 video results per source candidate",
    "htv_youtube_search_raw.csv": "Global YouTube search raw results (not channel‑restricted)",
    "htv_youtube_search_results.csv": "Filtered YouTube search results (videos only)",
    "htv_exact_matches.csv": "Exact title matches between source candidate and video title",
    "htv_decimal_matches.csv": "Matches after decimal normalisation of titles",
    "htv_high_candidates.csv": "High‑ranking candidate set used for further processing",
    "htv_improved_exact_matches.csv": "Improved exact‑match based on article‑video similarity",
    "htv_source_matches.csv": "Finalised source‑to‑video matches before manual review",
    "htv_unmatched_169.csv": "Subset of 169 source candidates still unmatched after stage‑A",
    "htv_unmatched_151.csv": "Subset of 151 source candidates still unmatched after stage‑B",
    "htv_unmatched_reranked.csv": "Re‑ranked unmatched list for possible further search",
    "htv_unmatched_summary.csv": "Summary of unmatched counts per stage",
    "htv_search_audit.csv": "Audit log of search attempts (timestamps, statuses)",
    "htv_search_source_summary.csv": "Source‑candidate coverage statistics per search method",
    "htv_channel_search_checkpoint.jsonl": "Checkpoint JSONL for resumable channel search",
    "htv_youtube_search_checkpoint.jsonl": "Checkpoint JSONL for resumable global YouTube search",
    "htv_match_summary.txt": "Human‑readable summary of previous matching runs",
    "htv_youtube_search_results.csv": "(duplicate entry for safety)",
    # scripts are listed elsewhere
}

def get_row_count(path: pathlib.Path) -> int:
    try:
        # wc -l includes header; we keep that count
        return int(os.popen(f"wc -l < {path}").read().strip())
    except Exception:
        return 0

def get_columns_csv(path: pathlib.Path) -> str:
    try:
        with path.open("r", encoding="utf-8") as f:
            header = f.readline().strip()
            return header
    except Exception:
        return ""

def get_columns_jsonl(path: pathlib.Path) -> str:
    try:
        with path.open("r", encoding="utf-8") as f:
            first = f.readline().strip()
            if not first:
                return ""
            obj = json.loads(first)
            return ",".join(obj.keys())
    except Exception:
        return ""

records = []
for p in BASE.iterdir():
    if p.is_file():
        ext = p.suffix.lower().lstrip('.')
        row_count = get_row_count(p) if ext in ("csv", "txt", "jsonl") else ""
        if ext == "csv":
            cols = get_columns_csv(p)
        elif ext == "jsonl":
            cols = get_columns_jsonl(p)
        else:
            cols = ""
        description = DESCRIPTIONS.get(p.name, "")
        # infer coverage from name patterns
        coverage = ""
        if "search" in p.name and "channel" in p.name:
            coverage = "Channel‑scoped YouTube search"
        elif "search" in p.name:
            coverage = "Global YouTube search"
        elif "exact" in p.name:
            coverage = "Exact title match"
        elif "decimal" in p.name:
            coverage = "Decimal normalised match"
        elif "unmatched" in p.name:
            coverage = "Unmatched source candidates"
        elif "audit" in p.name:
            coverage = "Search audit log"
        elif "summary" in p.name:
            coverage = "Summary statistics"
        elif "source_matches" in p.name:
            coverage = "Verified source‑video mapping"
        else:
            coverage = ""
        records.append([
            str(p),
            ext,
            row_count,
            cols,
            description,
            coverage,
        ])

# Write inventory CSV
with OUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["file_path", "file_type", "row_count", "columns", "description", "coverage_note"])
    for r in records:
        writer.writerow(r)

print(f"Inventory written to {OUT}")
