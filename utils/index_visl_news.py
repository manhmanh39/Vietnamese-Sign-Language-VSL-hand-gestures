#!/usr/bin/env python3
"""Create SQLite + FTS5 index for ViSL-News manifest.
Generates `visl_news.db` with a virtual table `articles` indexed on text.
"""

import sqlite3
import csv
from pathlib import Path

def main():
    base = Path(__file__).resolve().parents[1] / "VSL_Dataset" / "ViSL-News"
    manifest_path = base / "news_manifest.csv"
    db_path = base / "visl_news.db"

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    # Enable FTS5
    cur.execute("DROP TABLE IF EXISTS articles")
    cur.execute(
        """
        CREATE VIRTUAL TABLE articles USING fts5(
            article_id UNINDEXED,
            publish_date UNINDEXED,
            split UNINDEXED,
            start_sec UNINDEXED,
            end_sec UNINDEXED,
            text,
            tokenize = 'porter'
        )
        """
    )
    with open(manifest_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = [(
            r['article_id'],
            r['publish_date'],
            r['split'],
            r['start_sec'],
            r['end_sec'],
            r['text']
        ) for r in reader]
    cur.executemany(
        "INSERT INTO articles (article_id, publish_date, split, start_sec, end_sec, text) VALUES (?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()
    print(f"SQLite FTS5 index created at {db_path}, rows: {len(rows)}")

if __name__ == "__main__":
    main()
