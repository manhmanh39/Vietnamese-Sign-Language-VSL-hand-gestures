#!/usr/bin/env python3
"""Benchmark 16-sample sliding-window Pose TCN inference and model-only end-to-end batches."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.training.train_pose_temporal_uniform_v4 import load_features
from scripts.training.train_pose_temporal_transformer import PoseTemporalTCN

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'data/processed/skeleton_viesign10k/skeleton_viesign10k_manifest.csv'
CKPT=ROOT/'research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed123_best.pt'
OUT=ROOT/'research_reports/webcam_pose_v5_benchmark.json'


def main():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint=torch.load(CKPT,map_location='cpu',weights_only=False)
    model=PoseTemporalTCN(num_classes=420).to(device);model.load_state_dict(checkpoint['model_state_dict']);model.eval()
    df=pd.read_csv(MANIFEST);test=df[df.split=='test'].head(920).reset_index(drop=True)
    features=load_features(test)
    latencies=[]
    with torch.inference_mode():
        for batch_size in (1,4,8,16,32):
            for start in range(0,len(features),batch_size):
                batch=features[start:start+batch_size].to(device)
                if device.type=='cuda':torch.cuda.synchronize()
                begin=time.perf_counter();model(batch)
                if device.type=='cuda':torch.cuda.synchronize()
                latencies.append(((time.perf_counter()-begin)*1000.0)/len(batch))
    arr=np.asarray(latencies)
    result={'architecture':'uniform Pose Temporal TCN v4 seed123','device':str(device),'model_only_ms_per_update_mean':round(float(arr.mean()),4),'model_only_ms_p50':round(float(np.percentile(arr,50)),4),'model_only_ms_p95':round(float(np.percentile(arr,95)),4),'batch_sizes_tested':[1,4,8,16,32],'throughput_updates_per_second':round(float(1000.0/arr.mean()),2),'end_to_end_webcam_latency_not_measured':True,'limitation':'No real browser/camera capture; webcam benchmark is model/batch only'}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
