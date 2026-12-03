"""
scripts/data/build_12k_vector_gallery.py
Builds the comprehensive 12,103-video VSL Vector Gallery for instant sub-millisecond retrieval.
Features:
- Multi-threaded CPU video reader + GPU Batch Forwarding
- Extracts 256-dimensional L2-normalized embedding for each sign video
- Saves full gallery dictionary to 'VSL_Dataset/checkpoints_metric/vsl_vector_gallery_12k.pt' (~12 MB)
- Allows query retrieval against all 6,163 VSL vocabulary words!
"""

import os
import sys
import time
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from scripts.training.train_metric_learning_model import MetricVSLClassifier

MANIFEST_PATH = Path("VSL_Dataset/full_12k_manifest.csv")
MODEL_PATH = Path("VSL_Dataset/checkpoints_metric/vsl_metric_cosface_best.pt")
OUTPUT_GALLERY_PATH = Path("VSL_Dataset/checkpoints_metric/vsl_vector_gallery_12k.pt")


def read_single_video(args: Tuple[int, str, str, str]) -> Optional[Tuple[int, str, str, str, np.ndarray]]:
    idx, sample_id, source_id, gloss, path = args
    if not os.path.exists(path):
        return None

    cap = cv2.VideoCapture(str(path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0 or not cap.isOpened():
        cap.release()
        return None

    start_f = int(total_frames * 0.08)
    end_f = int(total_frames * 0.92)
    if end_f <= start_f + 16:
        start_f, end_f = 0, total_frames

    target_indices = set(np.linspace(start_f, end_f - 1, 16, dtype=int))
    frames = []
    f_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        if f_idx in target_indices:
            h, w = frame.shape[:2]
            crop_size = min(h, w)
            top = (h - crop_size) // 2
            left = (w - crop_size) // 2
            cropped = frame[top:top + crop_size, left:left + crop_size]
            resized = cv2.resize(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB), (224, 224))
            frames.append(resized)
            if len(frames) == 16:
                break
        f_idx += 1

    cap.release()
    while len(frames) < 16:
        frames.append(frames[-1] if frames else np.zeros((224, 224, 3), dtype=np.uint8))

    return idx, sample_id, source_id, gloss, np.array(frames[:16], dtype=np.uint8)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"==================================================================")
    print(f"BUILDING 12K VSL VECTOR GALLERY ON {device}")
    print(f"==================================================================")

    df = pd.read_csv(MANIFEST_PATH)
    total_samples = len(df)
    print(f"Loaded manifest with {total_samples} samples across {df['gloss'].nunique()} unique glosses.")

    # 1. Load ResNet50 Backbone
    ckpt_res = Path("/home/embiekhochiu/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth")
    res50 = models.resnet50()
    res50.load_state_dict(torch.load(ckpt_res, map_location="cpu"))
    spatial_backbone = nn.Sequential(*list(res50.children())[:-1]).to(device).eval()

    # 2. Load Metric Learning Temporal Encoder
    ckpt_metric = torch.load(MODEL_PATH, map_location="cpu")
    num_classes = ckpt_metric["num_classes"]
    hidden_dim = ckpt_metric["hidden_dim"]
    embedding_dim = ckpt_metric["embedding_dim"]

    encoder = MetricVSLClassifier(
        num_classes=num_classes,
        feature_dim=2048,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim
    ).to(device)

    # Load float32 state dict
    float_state = {k: v.float().to(device) for k, v in ckpt_metric["model_state_dict"].items()}
    encoder.load_state_dict(float_state)
    encoder.eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    # Chunk processing with multi-threaded loading and GPU batching
    batch_size = 8
    tasks = [
        (i, row["sample_id"], row["source_id"], row["gloss"], row["video_path"])
        for i, row in df.iterrows()
    ]

    all_embeddings = []
    metadata_list = []

    print(f"\nExtracting embeddings in batches of {batch_size}...")
    t_start = time.time()
    processed_count = 0

    with ThreadPoolExecutor(max_workers=8) as pool:
        for b_start in range(0, total_samples, batch_size):
            b_end = min(b_start + batch_size, total_samples)
            sub_tasks = tasks[b_start:b_end]

            # Parallel frame decode
            results = list(pool.map(read_single_video, sub_tasks))
            valid_results = [r for r in results if r is not None]

            if not valid_results:
                continue

            # Batch tensors
            batch_frames = np.stack([r[4] for r in valid_results])  # [B, 16, 224, 224, 3]
            b_curr = batch_frames.shape[0]

            # Convert to GPU tensor
            t_in = torch.tensor(batch_frames, device=device, dtype=torch.float32).permute(0, 1, 4, 2, 3) / 255.0
            t_in = (t_in - mean.unsqueeze(0)) / std.unsqueeze(0)  # [B, 16, 3, 224, 224]

            with torch.no_grad():
                # Spatial ResNet50
                t_frames = t_in.view(b_curr * 16, 3, 224, 224)
                spatial_feats = spatial_backbone(t_frames).flatten(1)  # [B*16, 2048]
                spatial_seq = spatial_feats.view(b_curr, 16, -1)  # [B, 16, 2048]

                # Temporal Metric Encoder
                embs = encoder.forward_embedding(spatial_seq)  # [B, 256] L2-normalized

            all_embeddings.append(embs.cpu().half())  # store in FP16 to keep file small

            for r in valid_results:
                metadata_list.append({
                    "sample_id": r[1],
                    "source_id": r[2],
                    "gloss": r[3],
                    "video_path": r[4]
                })

            processed_count += b_curr
            if processed_count % 1024 < batch_size or processed_count == total_samples:
                elapsed = time.time() - t_start
                rate = processed_count / max(1.0, elapsed)
                eta = (total_samples - processed_count) / max(0.1, rate)
                print(f"[{processed_count:05d}/{total_samples}] Processed at {rate:.1f} clips/s | ETA: {eta:.1f}s")

    all_embeddings_tensor = torch.cat(all_embeddings, dim=0)  # [N, 256] FP16
    print(f"\nExtracted embeddings shape: {all_embeddings_tensor.shape}")
    print(f"Extraction completed in {time.time()-t_start:.2f}s!")

    # 3. Save Gallery Dictionary
    gallery = {
        "num_samples": all_embeddings_tensor.shape[0],
        "embedding_dim": embedding_dim,
        "embeddings": all_embeddings_tensor,  # [12103, 256] in float16
        "metadata": metadata_list,
        "unique_gloss_count": len(set(m["gloss"] for m in metadata_list)),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    OUTPUT_GALLERY_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(gallery, OUTPUT_GALLERY_PATH)
    file_size_mb = OUTPUT_GALLERY_PATH.stat().st_size / 1e6
    print(f"==================================================================")
    print(f"GALLERY SAVED SUCCESSFULLY!")
    print(f"File Path   : {OUTPUT_GALLERY_PATH}")
    print(f"File Size   : {file_size_mb:.2f} MB")
    print(f"Total Videos: {gallery['num_samples']}")
    print(f"Total Gloss : {gallery['unique_gloss_count']} unique Vietnamese sign words")
    print(f"==================================================================")


if __name__ == "__main__":
    main()
