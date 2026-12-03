
import requests
import pandas as pd
import time

API_KEY = "AIzaSyC0Xo3-oGP6HUvYdF8AhceLPcJ3rAZDbso"

CHANNEL_ID = "UCZYKmEA2iQOSbyKc6xj5Vfw"

BASE_URL = "https://www.googleapis.com/youtube/v3/search"

# 27/01/2024 - 28/01/2024 theo giờ Việt Nam
PUBLISHED_AFTER = "2024-01-26T17:00:00Z"
PUBLISHED_BEFORE = "2024-01-28T17:00:00Z"

videos = []
next_page_token = None

while True:
    params = {
        "key": API_KEY,
        "channelId": CHANNEL_ID,
        "part": "snippet",
        "type": "video",
        "publishedAfter": PUBLISHED_AFTER,
        "publishedBefore": PUBLISHED_BEFORE,
        "maxResults": 50,
    }

    if next_page_token:
        params["pageToken"] = next_page_token

    response = requests.get(BASE_URL, params=params)
    response.raise_for_status()
    data = response.json()

    for item in data.get("items", []):
        snippet = item["snippet"]
        video_id = item["id"]["videoId"]

        videos.append({
            "video_id": video_id,
            "title": snippet["title"],
            "description": snippet["description"],
            "published_at": snippet["publishedAt"],
            "channel_title": snippet["channelTitle"],
            "url": f"https://www.youtube.com/watch?v={video_id}"
        })

    print(f"Đã lấy: {len(videos)} video")

    next_page_token = data.get("nextPageToken")

    if not next_page_token:
        break

    time.sleep(0.2)

df = pd.DataFrame(videos)

if not df.empty:
    df["published_at"] = pd.to_datetime(
        df["published_at"], utc=True
    ).dt.tz_convert("Asia/Ho_Chi_Minh")

    df = df.sort_values("published_at")

df.to_csv(
    "htv_videos_2024_01_27_28.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== KẾT QUẢ ==========")
print(f"Tổng số video: {len(df)}")
print(df[["published_at", "title", "url"]].to_string(index=False))
print("\nĐã lưu CSV!")
