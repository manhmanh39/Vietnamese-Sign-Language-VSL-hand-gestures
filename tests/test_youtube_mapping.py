import pandas as pd
from yt_dlp import YoutubeDL

CSV = "VSL_Dataset/ViSL-News/source_candidates.csv"

df = pd.read_csv(CSV).head(10)

opts = {
    "quiet": True,
    "no_warnings": True,
    "extract_flat": True,
    "skip_download": True,
}

with YoutubeDL(opts) as ydl:
    for i, row in df.iterrows():
        slug = row["source_candidate"]
        query = slug.replace("-", " ")

        print(f"\n{'='*80}")
        print(f"[{i+1}/10] {slug}")

        try:
            result = ydl.extract_info(
                f"ytsearch5:HTV Tin Tức {query}",
                download=False
            )

            entries = result.get("entries", []) or []

            for rank, video in enumerate(entries, 1):
                print(
                    f"{rank}. {video.get('title')}\n"
                    f"   Channel: {video.get('channel') or video.get('uploader')}\n"
                    f"   URL: {video.get('url') or video.get('webpage_url')}"
                )

        except Exception as e:
            print("ERROR:", str(e)[:300])
