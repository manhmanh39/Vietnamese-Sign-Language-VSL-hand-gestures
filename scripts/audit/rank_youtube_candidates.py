import re
import unicodedata
import pandas as pd
from difflib import SequenceMatcher
from yt_dlp import YoutubeDL

CSV = "VSL_Dataset/ViSL-News/source_candidates.csv"
OUT = "VSL_Dataset/ViSL-News/youtube_candidates_test.csv"

def normalize(text):
    text = str(text).lower().replace("đ", "d")
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return " ".join(re.findall(r"[a-z0-9]+", text))

df = pd.read_csv(CSV).head(10)
results = []

opts = {
    "quiet": True,
    "no_warnings": True,
    "extract_flat": True,
    "skip_download": True,
}

with YoutubeDL(opts) as ydl:
    for _, row in df.iterrows():
        slug = row["source_candidate"]
        query = slug.replace("-", " ")

        print(f"\nSearching: {slug}")

        try:
            data = ydl.extract_info(
                f"ytsearch10:HTV Tin Tức {query}",
                download=False
            )

            for video in data.get("entries", []) or []:
                title = video.get("title") or ""
                channel = video.get("channel") or video.get("uploader") or ""

                a = normalize(slug)
                b = normalize(title)

                similarity = SequenceMatcher(None, a, b).ratio()
                channel_match = "HTV Tin Tức" in channel

                score = similarity * 85 + (15 if channel_match else 0)

                results.append({
                    "source_candidate": slug,
                    "title": title,
                    "channel": channel,
                    "title_similarity": round(similarity * 100, 2),
                    "channel_match": channel_match,
                    "score": round(score, 2),
                    "video_id": video.get("id"),
                    "url": video.get("webpage_url") or video.get("url"),
                })

        except Exception as e:
            print("ERROR:", str(e)[:200])

result = pd.DataFrame(results)

if not result.empty:
    result = result.sort_values(
        ["source_candidate", "score"],
        ascending=[True, False]
    )
    result.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("\n========== TOP CANDIDATES ==========")
    for slug, group in result.groupby("source_candidate", sort=False):
        print(f"\n{slug}")
        print(group.head(3)[
            ["title", "channel", "title_similarity", "score", "url"]
        ].to_string(index=False))

    print(f"\nSaved: {OUT}")
else:
    print("No results found.")
