import pandas as pd
from yt_dlp import YoutubeDL

df = pd.read_csv(
    "VSL_Dataset/ViSL-News/youtube_candidates_test.csv"
)

df = df[df["title_similarity"] >= 95]

urls = df["url"].dropna().drop_duplicates().tolist()

opts = {
    "quiet": True,
    "no_warnings": True,
    "skip_download": True,
}

results = []

with YoutubeDL(opts) as ydl:
    for url in urls:
        try:
            info = ydl.extract_info(url, download=False)

            results.append({
                "video_id": info.get("id"),
                "title": info.get("title"),
                "channel": info.get("channel"),
                "duration": info.get("duration"),
                "upload_date": info.get("upload_date"),
                "url": url,
            })

            print(
                info.get("title"),
                "|", info.get("duration"), "seconds",
                "|", info.get("channel"),
            )

        except Exception as e:
            print("ERROR:", url, str(e)[:200])

pd.DataFrame(results).to_csv(
    "VSL_Dataset/ViSL-News/verified_videos_test.csv",
    index=False
)

print("\nSaved verified_videos_test.csv")
