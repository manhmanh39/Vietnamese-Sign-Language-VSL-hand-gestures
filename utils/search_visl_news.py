#!/usr/bin/env python3
"""Search ViSL-News corpus via SQLite FTS5.
Usage:
  python search_visl_news.py --query "keyword" [--start YYYY-MM-DD] [--end YYYY-MM-DD]
"""

import argparse
import sqlite3
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).resolve().parents[1] / "VSL_Dataset" / "ViSL-News"
DB_PATH = BASE / "visl_news.db"

def parse_date(s: str) -> str:
    # Return ISO date string; SQLite stores full datetime but we compare prefix
    try:
        dt = datetime.fromisoformat(s)
        return dt.date().isoformat()
    except Exception:
        raise argparse.ArgumentTypeError(f"Invalid date: {s}")

def main():
    parser = argparse.ArgumentParser(description="Search ViSL-News")
    parser.add_argument("--query", required=True, help="Full‑text query string (FTS5 syntax)")
    parser.add_argument("--start", type=parse_date, help="Start publish date (inclusive) ISO YYYY‑MM‑DD")
    parser.add_argument("--end", type=parse_date, help="End publish date (inclusive) ISO YYYY‑MM‑DD")
    parser.add_argument("--limit", type=int, default=20, help="Maximum results to display")
    args = parser.parse_args()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    sql = "SELECT article_id, publish_date, snippet(articles, -1, '[', ']', ' ...', 20) AS snippet FROM articles WHERE articles MATCH ?"
    params = [args.query]
    if args.start:
        sql += " AND publish_date >= ?"
        params.append(args.start)
    if args.end:
        sql += " AND publish_date <= ?"
        params.append(args.end)
    sql += " ORDER BY rank LIMIT ?"
    params.append(args.limit)

    cur.execute(sql, params)
    rows = cur.fetchall()
    if not rows:
        print("No results found.")
        return
    for aid, pub, snippet in rows:
        print(f"{aid}\t{pub}\t{snippet}")

if __name__ == "__main__":
    main()
