#!/usr/bin/env python3
"""Generate a manifest CSV for ViSL-News dataset.
The manifest contains:
- article_id (file_id from all_metadata.csv)
- publish_date (ISO timestamp derived from file modification time)
- split (train/val/test)
- start_sec, end_sec (optional temporal bounds)
- text (optional snippet)
"""

import csv
import os
from datetime import datetime, timezone
from pathlib import Path

def main():
    base = Path(__file__).resolve().parents[1] / "VSL_Dataset" / "ViSL-News"
    meta_path = base / "all_metadata.csv"
    manifest_path = base / "news_manifest.csv"

    with open(meta_path, newline="", encoding="utf-8") as f_in, open(manifest_path, "w", newline="", encoding="utf-8") as f_out:
        reader = csv.DictReader(f_in)
        fieldnames = ["article_id", "publish_date", "split", "start_sec", "end_sec", "text"]
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()
        for row in reader:
            # Derive a pseudo publish_date from file's modification time (the CSV file itself)
            # Since rows are not separate files, we use the dataset folder's mtime.
            mtime = os.path.getmtime(meta_path)
            publish_date = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
            writer.writerow({
                "article_id": row["file_id"],
                "publish_date": publish_date,
                "split": row.get("split", ""),
                "start_sec": row.get("start", ""),
                "end_sec": row.get("end", ""),
                "text": row.get("text", "").replace("\n", " ")[:200],
            })
    print(f"Manifest written to {manifest_path}")

if __name__ == "__main__":
    main()
