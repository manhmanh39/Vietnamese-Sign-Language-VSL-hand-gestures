#!/usr/bin/env python3
"""
Downloader for the VieSign-10K dataset from Zenodo.
It downloads the zip (≈5.9 GB) with resume support, extracts it
into VSL_Dataset/VieSign-10K, and writes a CSV report.
"""

import os
import sys
import subprocess
import hashlib
import csv
from pathlib import Path

def log(msg: str) -> None:
    print(msg, flush=True)

def download_zip(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Use wget with resume (-c) if available
    cmd = ["wget", "-c", "-O", str(dest), url]
    log(f"Downloading {url} → {dest}")
    subprocess.check_call(cmd)
    return dest

def extract_zip(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["unzip", "-o", str(zip_path), "-d", str(out_dir)]
    log(f"Extracting {zip_path} → {out_dir}")
    subprocess.check_call(cmd)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    url = "https://zenodo.org/records/17943573/files/VieSign10K.zip?download=1"
    dataset_dir = Path(__file__).resolve().parent.parent / "VSL_Dataset" / "VieSign-10K"
    zip_path = dataset_dir.with_suffix('.zip')

    try:
        download_zip(url, zip_path)
    except subprocess.CalledProcessError as e:
        log(f"Download failed: {e}")
        sys.exit(1)

    if not zip_path.is_file() or zip_path.stat().st_size < 1_000_000:
        log("Downloaded file looks too small, aborting.")
        sys.exit(1)

    try:
        extract_zip(zip_path, dataset_dir)
    except subprocess.CalledProcessError as e:
        log(f"Extraction failed: {e}")
        sys.exit(1)

    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    count = sum(1 for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() in video_exts)
    log(f"Found {count} video files in VieSign-10K.")

    report_path = Path(__file__).resolve().parent.parent / "VSL_Dataset" / "download_report.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "status", "files", "size_MB", "error"])
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow({"dataset": "VieSign-10K", "status": "completed", "files": count, "size_MB": round(zip_path.stat().st_size / (1024**2), 2), "error": ""})
    log(f"Report updated at {report_path}")

if __name__ == "__main__":
    main()
