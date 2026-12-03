#!/usr/bin/env python3
"""Benchmark the frozen DWPose TCN for latency and throughput."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from scripts.training.train_dwpose_tcn_research import DWPoseDataset, DWPoseTCN

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "research_checkpoints/dwpose_tcn/dwpose_tcn_seed42_best.pt"
MANIFEST = ROOT / "data/processed/skeleton_islr_manifest.csv"
OUT = ROOT / "research_reports/dwpose_tcn/dwpose_seed42_benchmark.json"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = DWPoseTCN(num_classes=100).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    df = pd.read_csv(MANIFEST)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    loader = DataLoader(DWPoseDataset(test_df), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    samples = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for features, _, _ in loader:
            batch_start = time.perf_counter()
            model(features.to(device, non_blocking=True))
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - batch_start) * 1000.0
            samples.extend([elapsed_ms / len(features)] * len(features))

    latencies = np.asarray(samples, dtype=np.float64)
    result = {
        "architecture": "DWPose 54-joint hand+body Temporal CNN",
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": "52f85887dc82b8a2fa563a1be2c32cedacef86929bbdb16297f5093e400997e3",
        "device": str(device),
        "batch_size": 64,
        "samples": len(latencies),
        "latency_ms_per_sample_mean": round(float(latencies.mean()), 4),
        "latency_ms_p50": round(float(np.percentile(latencies, 50)), 4),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 4),
        "throughput_samples_per_second": round(float(1000.0 / latencies.mean()), 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / 1024**2, 2) if device.type == "cuda" else 0.0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(__import__("json").dumps(result, indent=2), encoding="utf-8")
    print(__import__("json").dumps(result, indent=2))


if __name__ == "__main__":
    main()
