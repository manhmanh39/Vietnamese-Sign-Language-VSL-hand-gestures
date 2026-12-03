#!/usr/bin/env python3
"""Cache first N TriViS pose sequences and CTC targets into one PyTorch artifact."""

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'adapters/trivis_sequence/v3/trivis_text_sign_v3_manifest.csv'
OUT=ROOT/'data/processed/trivis_ctc_cache.pt'


def flatten(row,target_frames=64):
    def frame_array(values):
        result=[]
        for frame in values:
            result.append(np.asarray([[np.asarray(p,dtype=np.float32).reshape(-1)[i] if i < len(np.asarray(p,dtype=np.float32).reshape(-1)) else 0.0 for i in range(3)] for p in frame],dtype=np.float32))
        return np.asarray(result,dtype=np.float32)
    pose=frame_array(row['pose_pts'])
    left=frame_array(row['left_hand_pts'])
    right=frame_array(row['right_hand_pts'])
    indices=np.linspace(0,len(pose)-1,target_frames).round().astype(int)
    pose=pose[indices];left=left[indices];right=right[indices]
    pose=np.pad(pose,((0,0),(0,max(0,33-pose.shape[1])),(0,0)))[:,:33,:]
    left=np.pad(left,((0,0),(0,max(0,21-left.shape[1])),(0,0)))[:,:21,:]
    right=np.pad(right,((0,0),(0,max(0,21-right.shape[1])),(0,0)))[:,:21,:]
    return np.concatenate([pose.reshape(target_frames,-1),left.reshape(target_frames,-1),right.reshape(target_frames,-1)],axis=-1).astype(np.float32)


def main():
    frame=pd.read_csv(MANIFEST)
    frame=frame[frame.split_v3.isin(('train','validation'))].head(100).reset_index(drop=True)
    shards=sorted(glob.glob(str(ROOT/'VSL_Dataset/TriViS-MediaPipe/data/*.parquet')))
    features=[];targets=[];glosses=[]
    vocab=['<blank>']+sorted({g for seq in frame.normalized_gloss_sequence for g in str(seq).split(' | ') if g})
    token_to_idx={g:i for i,g in enumerate(vocab)}
    for _,row in frame.iterrows():
        shard=shards[int(row.shard)]
        table=pq.read_table(shard,columns=['pose_pts','left_hand_pts','right_hand_pts','key'])
        match=table.to_pandas().query('key == @row.key')
        if match.empty:
            continue
        found=match.iloc[0].to_dict()
        features.append(flatten(found));targets.append([token_to_idx[g] for g in str(row.normalized_gloss_sequence).split(' | ') if g in token_to_idx]);glosses.append(str(row.normalized_gloss_sequence))
    OUT.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'features':[torch.from_numpy(x) for x in features],'targets':[torch.tensor(x,dtype=torch.long) for x in targets],'glosses':glosses,'vocab':vocab,'splits':frame.split_v3.tolist()},OUT)
    print(json.dumps({'cache':str(OUT.relative_to(ROOT)),'sequences':len(features),'vocab':len(vocab)-1,'bytes':OUT.stat().st_size},indent=2))

if __name__=='__main__':main()
