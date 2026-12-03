#!/usr/bin/env python3
"""
Extract body keypoints from VieSign-10K videos using torchvision's keypoint_rcnn.
The script processes videos in VSL_Dataset/VieSign-10K/VieSign10K/video_raw
and stores per‑frame keypoints as .npz files under data/processed/skeleton_viesign10k.
A manifest CSV (skeleton_viesign10k_manifest.csv) linking to the original ISLR manifest
is also created.

Limitations:
- Only body keypoints (COCO 17) are extracted (no hand landmarks).
- Frames are sampled every `frame_step` to reduce runtime.
- The script skips already processed videos for resumability.
"""

import os
import cv2
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from torchvision.models.detection import keypoint_rcnn
from torchvision.transforms import functional as F

ROOT = Path(__file__).resolve().parents[2]  # project root
MANIFEST_PATH = ROOT / "data" / "processed" / "islr_manifest.csv"
OUT_DIR = ROOT / "data" / "processed" / "skeleton_viesign10k"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MANIFEST = OUT_DIR / "skeleton_viesign10k_manifest.csv"

# Load ISLR manifest to reuse splits and class ids
islr_df = pd.read_csv(MANIFEST_PATH)
islr_df = islr_df[["sample_id", "split", "class_id", "video_path"]]

# Model setup (use GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = keypoint_rcnn.keypointrcnn_resnet50_fpn(pretrained=True)
model.to(device)
model.eval()

frame_step = 5  # sample every 5th frame to speed up

records = []

for idx, row in islr_df.iterrows():
    video_rel = row["video_path"]
    video_path = ROOT / video_rel
    video_id = Path(video_rel).stem
    out_npz = OUT_DIR / f"{video_id}.npz"
    if out_npz.exists():
        records.append({
            "sample_id": row["sample_id"],
            "skeleton_path": str(out_npz.relative_to(ROOT)),
            "split": row["split"],
            "class_id": row["class_id"],
        })
        continue
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_step == 0:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = F.to_tensor(img).to(device)
            with torch.no_grad():
                output = model([img_tensor])
            if len(output[0]["keypoints"]) > 0:
                kp = output[0]["keypoints"][0].cpu().numpy()
            else:
                kp = np.zeros((17, 3), dtype=np.float32)
            frames.append(kp)
        frame_idx += 1
    cap.release()
    if len(frames) == 0:
        keypoints = np.empty((0, 17, 3), dtype=np.float32)
    else:
        keypoints = np.stack(frames)
    np.savez_compressed(out_npz, keypoints=keypoints)
    records.append({
        "sample_id": row["sample_id"],
        "skeleton_path": str(out_npz.relative_to(ROOT)),
        "split": row["split"],
        "class_id": row["class_id"],
    })
    if (idx + 1) % 100 == 0:
        print(f"Processed {idx+1}/{len(islr_df)} videos")

manifest_df = pd.DataFrame(records)
manifest_df.to_csv(OUT_MANIFEST, index=False)
print("[Extraction] Completed. Manifest saved to", OUT_MANIFEST)
