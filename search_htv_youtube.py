
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import time
import threading
import pandas as pd
import yt_dlp
from unidecode import unidecode

ROOT = Path("VSL_Dataset/ViSL-News")
INPUT_FILE = ROOT / "source_candidates.csv"
CHECKPOINT_FILE = ROOT / "htv_youtube_search_checkpoint.jsonl"
OUTPUT_FILE = ROOT / "htv_youtube_search_results.csv"
RAW_FILE = ROOT / "htv_youtube_search_raw.csv"
ERROR_FILE = ROOT / "htv_youtube_search_errors.csv"

SEARCH_LIMIT = 20
TOP_K = 3
MAX_WORKERS = 200

write_lock = threading.Lock()

def normalize(text):
    text = unidecode(str(text or "")).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())

def make_query(source):
    return str(source).replace("-", " ").strip()

def is_htv_channel(entry):
    fields = [
        entry.get("channel"),
        entry.get("uploader"),
        entry.get("channel_url"),
        entry.get("uploader_url"),
    ]
    combined = normalize(" ".join(str(x or "") for x in fields))

    # Có thể bổ sung tên/handle chính thức nếu metadata thực tế khác.
    markers = [
        "htv tin tuc",
        "htv news",
        "htv dai phat thanh va truyen hinh",
        "htv com vn",
    ]
    return any(x in combined for x in markers)

def load_completed():
    completed = set()
    if not CHECKPOINT_FILE.exists():
        return completed

    with CHECKPOINT_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
                if record.get("status") == "success":
                    completed.add(record["source_candidate"])
            except (json.JSONDecodeError, KeyError):
                continue
    return completed

def save_checkpoint(record):
    with write_lock:
        with CHECKPOINT_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

def search_one(source):
    query = make_query(source)
    search_query = f"{query} HTV Tin Tức"

    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": True,
        "ignoreerrors": True,
        "socket_timeout": 30,
        "retries": 2,
    }

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(
            f"ytsearch{SEARCH_LIMIT}:{search_query}",
            download=False,
        )

    entries = (info or {}).get("entries") or []
    raw = []

    for rank, entry in enumerate(entries, 1):
        if not entry:
            continue

        video_id = entry.get("id")
        if not video_id:
            continue

        raw.append({
            "source_candidate": source,
            "search_query": search_query,
            "search_rank": rank,
            "video_id": video_id,
            "title": entry.get("title"),
            "channel": entry.get("channel") or entry.get("uploader"),
            "channel_url": entry.get("channel_url") or entry.get("uploader_url"),
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "is_htv_channel": is_htv_channel(entry),
        })

    htv = [x for x in raw if x["is_htv_channel"]][:TOP_K]

    # Nếu không nhận diện được kênh, giữ lại top 3 để không mất ứng viên.
    selected = htv if htv else raw[:TOP_K]

    return {
        "source_candidate": source,
        "search_query": search_query,
        "status": "success",
        "raw": raw,
        "selected": selected,
    }

def export_results():
    records = []
    raw_records = []

    if not CHECKPOINT_FILE.exists():
        return

    with CHECKPOINT_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if record.get("status") != "success":
                continue

            raw_records.extend(record.get("raw", []))
            records.extend(record.get("selected", []))

    raw_df = pd.DataFrame(raw_records)
    result_df = pd.DataFrame(records)

    if not raw_df.empty:
        raw_df = raw_df.drop_duplicates(
            subset=["source_candidate", "video_id"]
        )
        raw_df.to_csv(RAW_FILE, index=False)

    if not result_df.empty:
        result_df = result_df.drop_duplicates(
            subset=["source_candidate", "video_id"]
        )
        result_df.to_csv(OUTPUT_FILE, index=False)

def main():
    df = pd.read_csv(INPUT_FILE)
    sources = (
        df["source_candidate"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    completed = load_completed()
    pending = [s for s in sources if s not in completed]

    print(f"Total: {len(sources)}")
    print(f"Completed: {len(completed)}")
    print(f"Remaining: {len(pending)}")
    print(f"Parallel workers: {MAX_WORKERS}")

    errors = []
    finished = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(search_one, source): source
            for source in pending
        }

        for future in as_completed(futures):
            source = futures[future]
            finished += 1

            try:
                record = future.result()
                save_checkpoint(record)

                selected = record["selected"]
                htv_count = sum(
                    x["is_htv_channel"] for x in selected
                )

                print(
                    f"[{finished}/{len(pending)}] "
                    f"{source} -> {len(selected)} candidates "
                    f"({htv_count} identified HTV)"
                )

            except Exception as e:
                error = {
                    "source_candidate": source,
                    "error": str(e),
                }
                errors.append(error)
                save_checkpoint({
                    "source_candidate": source,
                    "status": "error",
                    "error": str(e),
                })
                print(f"[{finished}/{len(pending)}] ERROR: {source}: {e}")

    export_results()

    if errors:
        pd.DataFrame(errors).to_csv(ERROR_FILE, index=False)

    print("\nFinished.")
    print(f"Selected results: {OUTPUT_FILE}")
    print(f"Raw results: {RAW_FILE}")
    print(f"Checkpoint: {CHECKPOINT_FILE}")
    print(f"Errors this run: {len(errors)}")

if __name__ == "__main__":
    main()
