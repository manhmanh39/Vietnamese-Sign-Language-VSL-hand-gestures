# synthetic_data_generator.py – creates a tiny dummy VSL dataset for demo purposes

"""Utility to generate a few synthetic video files and a corresponding manifest.

The generated videos are 1‑second black clips with a simple text overlay.
Each video is paired with a dummy gloss label (e.g., "GLoss1").
This is ONLY for a lightweight demo when the real datasets are unavailable.
"""

import os
import csv
from pathlib import Path
import subprocess

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def create_dummy_video(path: Path, text: str):
    # Use ffmpeg to create a 1‑second black video with overlay text.
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi",
        "-i", "color=c=black:s=640x480:d=1",
        "-vf", f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{text}':fontcolor=white:fontsize=24:x=10:y=10",
        str(path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def main():
    base = Path("datasets/synthetic")
    ensure_dir(base)
    manifest_path = base / "manifest.csv"
    with open(manifest_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["video_path", "gloss"])
        for i in range(1, 6):
            video_file = base / f"demo_{i}.mp4"
            gloss = f"GLoss{i}"
            create_dummy_video(video_file, f"Demo {i}")
            writer.writerow([str(video_file), gloss])
    print(f"Synthetic dataset created at {base}")

if __name__ == "__main__":
    main()
