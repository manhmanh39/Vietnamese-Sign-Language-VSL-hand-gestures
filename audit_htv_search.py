
from pathlib import Path
import re
import pandas as pd
from unidecode import unidecode
from rapidfuzz import fuzz

ROOT = Path("VSL_Dataset/ViSL-News")

sources = pd.read_csv(ROOT / "source_candidates.csv")
selected = pd.read_csv(ROOT / "htv_youtube_search_results.csv")

def normalize(text):
    text = unidecode(str(text or "")).lower()
    text = re.sub(r"(?<=\d)[,.](?=\d)", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())

# Đọc mapping đã có
known = []
for filename in [
    "htv_exact_matches.csv",
    "htv_decimal_matches.csv",
]:
    path = ROOT / filename
    if path.exists():
        df = pd.read_csv(path)
        required = {"source_candidate", "video_id", "title"}
        if required.issubset(df.columns):
            known.append(df[list(required)])

if known:
    known = pd.concat(known, ignore_index=True)
    known = known.drop_duplicates(
        subset=["source_candidate", "video_id"]
    )
else:
    known = pd.DataFrame(
        columns=["source_candidate", "video_id", "title"]
    )

known_sources = set(known["source_candidate"])

# Chấm điểm tiêu đề ứng viên
rows = []

for _, row in selected.iterrows():
    source = row["source_candidate"]
    title = row.get("title", "")

    a = normalize(source.replace("-", " "))
    b = normalize(title)

    rows.append({
        **row.to_dict(),
        "similarity": fuzz.ratio(a, b),
        "token_similarity": fuzz.token_sort_ratio(a, b),
        "already_mapped": source in known_sources,
        "candidate_type": (
            "identified_HTV"
            if row.get("is_htv_channel") is True
            else "unverified"
        ),
    })

audit = pd.DataFrame(rows)

audit = audit.sort_values(
    ["source_candidate", "similarity"],
    ascending=[True, False]
)

audit.to_csv(ROOT / "htv_search_audit.csv", index=False)

# Tổng hợp theo source
summary = []

for source in sources["source_candidate"].dropna().unique():
    group = audit[audit.source_candidate == source]

    htv = group[group.is_htv_channel == True]
    unverified = group[group.is_htv_channel != True]

    summary.append({
        "source_candidate": source,
        "already_mapped": source in known_sources,
        "candidate_count": len(group),
        "identified_htv_count": len(htv),
        "unverified_count": len(unverified),
        "best_htv_similarity": (
            htv.similarity.max() if len(htv) else None
        ),
        "best_unverified_similarity": (
            unverified.similarity.max()
            if len(unverified) else None
        ),
    })

summary = pd.DataFrame(summary)
summary.to_csv(ROOT / "htv_search_source_summary.csv", index=False)

print("=== AUDIT SUMMARY ===")
print("Total sources:", len(sources))
print("Already mapped:", len(known_sources))
print("Sources searched:", audit.source_candidate.nunique())
print("Sources with identified HTV:",
      (summary.identified_htv_count > 0).sum())
print("Sources with only unverified candidates:",
      ((summary.identified_htv_count == 0) &
       (summary.candidate_count > 0)).sum())
print("Sources without candidates:",
      (summary.candidate_count == 0).sum())

print("\n=== SIMILARITY DISTRIBUTION ===")
print(audit.similarity.describe())

print("\n=== TOP UNMAPPED HTV CANDIDATES ===")
review = audit[
    (audit.is_htv_channel == True) &
    (~audit.already_mapped)
].sort_values("similarity", ascending=False)

print(review[[
    "source_candidate", "title", "video_id",
    "similarity", "token_similarity"
]].head(30).to_string(index=False))

print("\nSaved:")
print(ROOT / "htv_search_audit.csv")
print(ROOT / "htv_search_source_summary.csv")
