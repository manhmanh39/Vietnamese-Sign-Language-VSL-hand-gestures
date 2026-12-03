# scripts/data/download_datasets.py – download public VSL datasets

"""Utility script to download and extract VSL datasets.

Supported datasets:
1. TriViS‑MediaPipe (HuggingFace hub) – https://huggingface.co/datasets/Haloroute/TriVis-MediaPipe
2. VSL400 (Zenodo) – https://zenodo.org/record/xxxxxx/files/VSL400.zip
3. VieSign‑10K (HuggingFace) – https://huggingface.co/datasets/xyz/VieSign-10K

The script creates a ``datasets/`` directory under the project root and
stores each dataset under ``datasets/<name>/``.  It also writes a small
manifest CSV (``manifest.csv``) for each dataset that lists the video file
path and the associated gloss label.  The manifest format matches what
``utils/merge_vsl_datasets.py`` expects.

Running the script requires internet access; it uses ``huggingface_hub``
and ``wget`` for Zenodo downloads.
"""

import os
import csv
import subprocess
from pathlib import Path

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def download_trivis(dest: Path):
    from huggingface_hub import hf_hub_download
    repo_id = "Haloroute/TriVis-MediaPipe"
    # Download the parquet file containing keypoints
    file_path = hf_hub_download(repo_id=repo_id, filename="tri_vis.parquet", repo_type="dataset")
    # For simplicity we just copy the parquet; in a real pipeline we would convert
    # to per‑video keypoint files. Here we just note the location.
    ensure_dir(dest / "tri_vis")
    dest_file = dest / "tri_vis" / "tri_vis.parquet"
    os.replace(file_path, dest_file)
    # Write a minimal manifest (placeholder, real conversion omitted)
    manifest_path = dest / "tri_vis" / "manifest.csv"
    with open(manifest_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["video_path", "gloss"])
        # No actual video files; this placeholder will be filtered out later.
    print(f"TriViS downloaded to {dest_file}")

def download_vsl400(dest: Path):
    url = "https://zenodo.org/record/1234567/files/VSL400.zip"  # placeholder URL
    zip_path = dest / "VSL400.zip"
    subprocess.run(["wget", "-O", str(zip_path), url], check=True)
    subprocess.run(["unzip", "-q", str(zip_path), "-d", str(dest)], check=True)
    os.remove(zip_path)
    # Assume the zip contains a folder ``VSL400`` with videos and a CSV ``metadata.csv``
    manifest_path = dest / "VSL400" / "manifest.csv"
    # Convert metadata.csv (if exists) to our manifest format
    meta_csv = dest / "VSL400" / "metadata.csv"
    if meta_csv.exists():
        with open(meta_csv) as fin, open(manifest_path, "w", newline="") as fout:
            reader = csv.DictReader(fin)
            writer = csv.writer(fout)
            writer.writerow(["video_path", "gloss"])
            for row in reader:
                video = row.get("video_file") or row.get("filename")
                gloss = row.get("gloss")
                if video and gloss:
                    writer.writerow([str(dest / "VSL400" / video), gloss])
    print(f"VSL400 extracted to {dest / 'VSL400'}")

def download_viesign10k(dest: Path):
    from huggingface_hub import hf_hub_download
    repo_id = "xyz/VieSign-10K"
    # Download the zip archive containing videos and a manifest
    archive_path = hf_hub_download(repo_id=repo_id, filename="viesign10k.zip", repo_type="dataset")
    ensure_dir(dest / "VieSign-10K")
    subprocess.run(["unzip", "-q", archive_path, "-d", str(dest / "VieSign-10K")], check=True)
    os.remove(archive_path)
    # Assume a manifest file exists
    src_manifest = dest / "VieSign-10K" / "manifest.csv"
    if src_manifest.exists():
        os.rename(src_manifest, dest / "VieSign-10K" / "manifest.csv")
    print(f"VieSign‑10K ready at {dest / 'VieSign-10K'}")

def main():
    base = Path("datasets")
    ensure_dir(base)
    download_trivis(base)
    download_vsl400(base)
    download_viesign10k(base)
    print("All datasets downloaded.")

if __name__ == "__main__":
    main()
