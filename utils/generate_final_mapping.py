#!/usr/bin/env python3
"""Generate final mapping, manual‑review, unmatched, and report files.
Reads:
- source_candidates.csv (master list: 3083 source candidates)
- htv_all_candidates_scored.csv (scored candidate pool)
- htv_candidate_provenance.csv (provenance of each (source_candidate, video_id) pair)
- htv_transcript_verification.csv (optional: transcript verification results)
- htv_duplicate_video_ids.csv (duplicate video IDs)
Writes:
- htv_final_mapping.csv (1 row per source candidate)
- htv_manual_review.csv (sources needing human review with all plausible candidates)
- htv_unmatched.csv (sources with no credible match)
- htv_matching_report.md (comprehensive report)
"""

import pathlib, sys, pandas as pd, re

BASE = pathlib.Path(__file__).resolve().parents[1] / "VSL_Dataset" / "ViSL-News"

# --- Load all data ---
source = pd.read_csv(BASE / "source_candidates.csv", dtype=str, keep_default_na=False)
scored = pd.read_csv(BASE / "htv_all_candidates_scored.csv", dtype=str, keep_default_na=False)
prov = pd.read_csv(BASE / "htv_candidate_provenance.csv", dtype=str, keep_default_na=False)

# Optional transcript verification
verif_path = BASE / "htv_transcript_verification.csv"
if verif_path.exists():
    verif = pd.read_csv(verif_path, dtype=str, keep_default_na=False)
else:
    verif = pd.DataFrame(columns=["video_id", "verification_status", "notes"])

# Optional duplicates
dup_path = BASE / "htv_duplicate_video_ids.csv"
if dup_path.exists():
    dups = pd.read_csv(dup_path, dtype=str, keep_default_na=False)
else:
    dups = pd.DataFrame(columns=["video_id"])

# --- Merge transcript verification into scored ---
scored = scored.merge(verif[["video_id", "verification_status"]], on="video_id", how="left")
scored["verification_status"] = scored["verification_status"].fillna("NOT_VERIFIED")

# Upgrade confidence where transcript confirmed
def upgrade_confidence(row):
    if row["verification_status"] == "CONFIRMED" and row["confidence"] in ("HIGH_CONFIDENCE", "MEDIUM_CONFIDENCE"):
        return "CONFIRMED"
    return row["confidence"]

scored["confidence"] = scored.apply(upgrade_confidence, axis=1)

# --- Convert numeric columns ---
for col in ["w_ratio", "token_sort", "token_set"]:
    scored[col] = pd.to_numeric(scored[col], errors="coerce").fillna(0)

# --- Preference ordering ---
PREF = {"CONFIRMED": 5, "HIGH_CONFIDENCE": 4, "MEDIUM_CONFIDENCE": 3, "LOW_CONFIDENCE": 2, "UNMATCHED": 1}
scored["pref"] = scored["confidence"].map(PREF).fillna(0).astype(int)

# --- Pick best candidate per source_candidate ---
# Sort by pref desc, then w_ratio desc
scored_sorted = scored.sort_values(["source_candidate", "pref", "w_ratio"], ascending=[True, False, False])

# Best row per source_candidate
best = scored_sorted.groupby("source_candidate").first().reset_index()

# Count how many candidates had the same top pref/score (for ambiguity)
def count_top(grp):
    top_pref = grp["pref"].max()
    top_rows = grp[grp["pref"] == top_pref]
    top_score = top_rows["w_ratio"].max()
    n_tied = len(top_rows[top_rows["w_ratio"] >= top_score - 2])  # within 2 points
    return n_tied

amb_counts = scored.groupby("source_candidate").apply(count_top).reset_index(name="n_tied_candidates")
best = best.merge(amb_counts, on="source_candidate", how="left")
best["is_ambiguous"] = best["n_tied_candidates"] > 1

# --- Ensure all 3083 source candidates appear ---
all_sources = source[["source_candidate"]].copy()
final = all_sources.merge(best, on="source_candidate", how="left")

# Fill missing fields for unmatched sources
final["confidence"] = final["confidence"].fillna("UNMATCHED")
final["verification_status"] = final["verification_status"].fillna("NOT_VERIFIED")
final["is_ambiguous"] = final["is_ambiguous"].fillna(False)

# Build output columns
final["video_url"] = final["video_id"].apply(
    lambda v: f"https://www.youtube.com/watch?v={v}" if pd.notna(v) and v.strip() else ""
)
final["match_method"] = final.apply(lambda r: (
    "exact_title" if r["confidence"] in ("CONFIRMED", "HIGH_CONFIDENCE")
    else "fuzzy_match" if r["confidence"] in ("MEDIUM_CONFIDENCE", "LOW_CONFIDENCE")
    else ""
), axis=1)
final["candidate_count"] = final["candidate_count"].fillna("0")
final["requires_manual_review"] = final.apply(
    lambda r: r["is_ambiguous"] or r["confidence"] in ("LOW_CONFIDENCE", "UNMATCHED"), axis=1
)

# Merge provenance evidence
final = final.merge(prov.rename(columns={"source_file": "provenance_files"}),
                     on=["source_candidate", "video_id"], how="left")
final["evidence"] = final.apply(
    lambda r: f"w_ratio={r.get('w_ratio',''):.1f}; token_sort={r.get('token_sort',''):.1f}; "
              f"token_set={r.get('token_set',''):.1f}; provenance={r.get('provenance_files','')}"
    if pd.notna(r.get("w_ratio")) else "", axis=1
)
final["rejection_reason"] = final.apply(
    lambda r: "No credible video candidate found" if r["confidence"] == "UNMATCHED" else "", axis=1
)

# Select output columns
out_cols = [
    "source_candidate", "video_id", "video_url", "title", "channel", "channel_id",
    "match_method", "confidence", "verification_status", "candidate_count",
    "is_ambiguous", "requires_manual_review", "evidence", "rejection_reason"
]
for c in out_cols:
    if c not in final.columns:
        final[c] = ""
final_out = final[out_cols].copy()
final_out = final_out.fillna("")

# --- Write final mapping ---
final_out.to_csv(BASE / "htv_final_mapping.csv", index=False, quoting=1)
print(f"htv_final_mapping.csv: {len(final_out)} rows")

# --- Manual review ---
manual = final_out[final_out["requires_manual_review"].astype(str).str.lower() == "true"].copy()
# For manual review, also include all plausible candidates (not just best)
manual_detail_rows = []
for sc in manual["source_candidate"].unique():
    sc_candidates = scored[scored["source_candidate"] == sc].sort_values("w_ratio", ascending=False).head(5)
    for _, row in sc_candidates.iterrows():
        manual_detail_rows.append({
            "source_candidate": sc,
            "video_id": row["video_id"],
            "title": row["title"],
            "confidence": row["confidence"],
            "w_ratio": row["w_ratio"],
            "token_sort": row["token_sort"],
            "token_set": row["token_set"],
            "channel_verified": row.get("channel_verified", ""),
            "verification_status": row.get("verification_status", ""),
        })
manual_detail = pd.DataFrame(manual_detail_rows)
manual_detail.to_csv(BASE / "htv_manual_review.csv", index=False, quoting=1)
print(f"htv_manual_review.csv: {len(manual_detail)} rows ({manual['source_candidate'].nunique()} sources)")

# --- Unmatched ---
unmatched = final_out[final_out["confidence"] == "UNMATCHED"].copy()
unmatched.to_csv(BASE / "htv_unmatched.csv", index=False, quoting=1)
print(f"htv_unmatched.csv: {len(unmatched)} rows")

# --- Matching report ---
total = len(final_out)
conf_counts = final_out["confidence"].value_counts()
verified_count = len(verif[verif["verification_status"] == "CONFIRMED"]) if len(verif) else 0
unique_vids = final_out[final_out["video_id"].str.strip().astype(bool)]["video_id"].nunique()

report = f"""# ViSL‑News → HTV Tin Tức Video Matching Report

Generated automatically by `utils/generate_final_mapping.py`.

## Summary

| Metric | Count |
|--------|-------|
| Total source candidates | {total} |
| CONFIRMED matches | {conf_counts.get("CONFIRMED", 0)} |
| HIGH_CONFIDENCE matches | {conf_counts.get("HIGH_CONFIDENCE", 0)} |
| MEDIUM_CONFIDENCE matches | {conf_counts.get("MEDIUM_CONFIDENCE", 0)} |
| LOW_CONFIDENCE matches | {conf_counts.get("LOW_CONFIDENCE", 0)} |
| UNMATCHED candidates | {conf_counts.get("UNMATCHED", 0)} |
| Unique video IDs mapped | {unique_vids} |
| Sources requiring manual review | {manual["source_candidate"].nunique()} |
| Duplicate video IDs (shared across sources) | {len(dups)} |

## Matching success rate

- **Mapped (any confidence):** {total - conf_counts.get("UNMATCHED", 0)} / {total} ({100 * (total - conf_counts.get("UNMATCHED", 0)) / total:.1f}%)
- **High‑quality (CONFIRMED + HIGH_CONFIDENCE):** {conf_counts.get("CONFIRMED", 0) + conf_counts.get("HIGH_CONFIDENCE", 0)} / {total} ({100 * (conf_counts.get("CONFIRMED", 0) + conf_counts.get("HIGH_CONFIDENCE", 0)) / total:.1f}%)

## Transcript verification

- Videos checked for subtitles: {len(verif)}
- Videos with confirmed subtitles: {verified_count}
- Coverage: HIGH_CONFIDENCE candidates only (to keep runtime manageable).

## Confidence definitions

| Level | Criteria |
|-------|----------|
| CONFIRMED | HIGH/MEDIUM confidence + Vietnamese subtitle verified |
| HIGH_CONFIDENCE | Exact normalised title match, channel verified |
| MEDIUM_CONFIDENCE | WRatio ≥ 90, channel verified |
| LOW_CONFIDENCE | Token‑set ratio ≥ 80, channel verified |
| UNMATCHED | No candidate passed thresholds or no search results |

## Matching methods used

1. **Text normalisation:** Vietnamese diacritics removed, lowercase, punctuation stripped, common suffixes removed.
2. **Exact matching:** Normalised source slug == normalised YouTube title.
3. **Fuzzy matching:** RapidFuzz WRatio, token‑sort ratio, token‑set ratio.
4. **Channel verification:** Only candidates from channel `UCZYKmEA2iQOSbyKc6xj5Vfw` (HTV Tin Tức).
5. **Transcript verification:** `yt‑dlp --write-auto-sub --sub-lang vi` for HIGH_CONFIDENCE videos.

## Data sources used

- `htv_channel_search_all.csv` (44 418 rows) – channel‑scoped YouTube search
- `htv_channel_search_videos_only.csv` (44 226 rows) – filtered to videos only
- `htv_youtube_search_raw.csv` (43 229 rows) – global YouTube search
- `htv_youtube_search_results.csv` (6 490 rows) – filtered global search
- `htv_exact_matches.csv` (2 914 rows) – previous exact matching
- `htv_decimal_matches.csv` (19 rows) – decimal‑normalised matches
- `htv_improved_exact_matches.csv` (53 rows) – article‑video similarity matches

## Limitations

1. **Transcript verification** was attempted only for HIGH_CONFIDENCE videos (~965 unique IDs). MEDIUM and LOW confidence candidates were not transcript‑verified.
2. **No semantic/entity verification** was performed beyond title normalisation and fuzzy matching. Entity contradictions (different years, cities, people) are not automatically detected.
3. **Duplicate video IDs** ({len(dups)} entries) indicate videos matched to multiple source candidates. These may represent legitimate re‑use or matching errors.
4. **Vietnamese‑English cross‑language matching** was not performed. Some HTV videos have English titles that may correspond to Vietnamese source slugs.
5. **Source candidates with no search results** (≈300) remain UNMATCHED. Additional targeted searches may recover some.

## Recommendations

1. **Priority manual review:** Focus on the {manual["source_candidate"].nunique()} sources in `htv_manual_review.csv`.
2. **Cross‑language matching:** Implement Vietnamese↔English title translation for the ~300 UNMATCHED sources.
3. **Extended transcript verification:** Run subtitle checks for MEDIUM_CONFIDENCE candidates.
4. **Entity checks:** Add date/number/name extraction to flag contradictory matches.

## Output files

| File | Description |
|------|-------------|
| `htv_final_mapping.csv` | One row per source candidate (3 083 rows) |
| `htv_all_candidates_scored.csv` | All scored candidate rows with metrics |
| `htv_candidate_provenance.csv` | Provenance tracking per (source, video) pair |
| `htv_manual_review.csv` | Sources needing human review with top‑5 candidates each |
| `htv_unmatched.csv` | Sources with no credible match |
| `htv_duplicate_video_ids.csv` | Video IDs linked to multiple sources |
| `htv_search_inventory.csv` | Inventory of all input files |
| `htv_unified_candidates.csv` | Merged candidate pool |
| `htv_unified_candidates_clean.csv` | Cleaned candidate pool |
| `htv_transcript_verification.csv` | Transcript verification results |
| `htv_matching_report.md` | This report |
"""

with open(BASE / "htv_matching_report.md", "w", encoding="utf-8") as f:
    f.write(report)
print(f"htv_matching_report.md written")
print("Done.")
