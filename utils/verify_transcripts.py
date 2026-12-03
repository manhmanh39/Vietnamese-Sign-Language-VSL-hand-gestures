#!/usr/bin/env python3
"""Transcript verification for HIGH_CONFIDENCE candidates only.
For each unique video_id with confidence == HIGH_CONFIDENCE:
1. Try to download Vietnamese auto‑sub via yt‑dlp.
2. Mark as CONFIRMED if subtitle obtained, NOT_VERIFIED otherwise.
Skips already‑cached subtitle files. Writes htv_transcript_verification.csv.
Runs with a 0.5s delay between requests to avoid rate limiting.
"""

import pathlib, pandas as pd, subprocess, time, sys

BASE = pathlib.Path(__file__).resolve().parents[1] / "VSL_Dataset" / "ViSL-News"
SCORED = BASE / "htv_all_candidates_scored.csv"
OUT = BASE / "htv_transcript_verification.csv"
CACHE = pathlib.Path(__file__).resolve().parents[1] / "cache" / "subtitles"
CACHE.mkdir(parents=True, exist_ok=True)

scored = pd.read_csv(SCORED, dtype=str, keep_default_na=False)
# Only HIGH_CONFIDENCE videos
high = scored[scored["confidence"] == "HIGH_CONFIDENCE"]
vids = sorted(high["video_id"].unique())
print(f"[verify] {len(vids)} unique HIGH_CONFIDENCE video IDs to check", flush=True)

results = []
for i, vid in enumerate(vids):
    # Check for any existing subtitle file (vtt, srt, etc.)
    existing = list(CACHE.glob(f"{vid}.*")) + list(CACHE.glob(f"{vid}.vi.*"))
    sub_files = [f for f in existing if f.suffix in ('.vtt', '.srt', '.json3')]
    if sub_files:
        results.append({"video_id": vid, "subtitle_path": str(sub_files[0]),
                         "verification_status": "CONFIRMED", "notes": "cached"})
        continue
    # Try downloading
    url = f"https://www.youtube.com/watch?v={vid}"
    cmd = [
        "yt-dlp", "--skip-download",
        "--write-auto-sub", "--sub-lang", "vi",
        "--convert-subs", "vtt",
        "-o", str(CACHE / f"{vid}.%(ext)s"),
        url,
    ]
    status = "NOT_VERIFIED"
    notes = ""
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        sub_files = [f for f in CACHE.glob(f"{vid}.*") if f.suffix in ('.vtt', '.srt')]
        if sub_files and sub_files[0].stat().st_size > 0:
            status = "CONFIRMED"
            notes = "subtitle downloaded"
        else:
            notes = "no subtitle found"
    except subprocess.TimeoutExpired:
        notes = "yt-dlp timeout"
    except subprocess.CalledProcessError as e:
        notes = f"yt-dlp error code {e.returncode}"
    except Exception as e:
        notes = str(e)[:100]
    results.append({"video_id": vid, "subtitle_path": str(CACHE / f"{vid}.vtt"),
                     "verification_status": status, "notes": notes})
    if (i + 1) % 50 == 0:
        print(f"[verify] {i+1}/{len(vids)} processed", flush=True)
    time.sleep(0.5)

pd.DataFrame(results).to_csv(OUT, index=False, quoting=1)
print(f"[verify] Done. Wrote {OUT} ({len(results)} entries)")
