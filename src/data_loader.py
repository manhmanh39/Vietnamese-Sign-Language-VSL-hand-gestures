# data_loader.py – loads synthetic VSL dataset for demo

"""Simple dataset class for the synthetic demo.

Each entry in ``datasets/synthetic/manifest.csv`` provides a video path and a gloss label.
For the demo we **do not actually read the video** – we generate a random RGB tensor
and a zero pose tensor (63‑dim per frame). This keeps the training fast and avoids
ffmpeg dependencies.
"""

import csv
from pathlib import Path
import torch
from torch.utils.data import Dataset

class SyntheticVSLDataset(Dataset):
    def __init__(self, manifest_path: Path, num_frames: int = 4, img_size: int = 224):
        self.records = []
        with open(manifest_path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.records.append({
                    "video_path": row["video_path"],
                    "gloss": row["gloss"],
                })
        self.gloss_to_idx = {g: i for i, g in enumerate(sorted({r["gloss"] for r in self.records}))}
        self.num_frames = num_frames
        self.img_size = img_size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        # Random RGB tensor: [T, C, H, W]
        rgb = torch.randn(self.num_frames, 3, self.img_size, self.img_size)
        # Pose tensor: zeros, shape [T, 63]
        pose = torch.zeros(self.num_frames, 63)
        label = self.gloss_to_idx[rec["gloss"]]
        return rgb, pose, label
