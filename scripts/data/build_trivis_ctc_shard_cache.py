#!/usr/bin/env python3
"""Build compact per-shard TriViS CTC pose caches for reusable continuous recognition training."""

import glob
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'VSL_Dataset/TriViS-MediaPipe/data'
DEFAULT_OUT=ROOT/'data/processed/trivis_ctc_shards'

def pose_flat(row,target=48):
    pose=np.asarray([[np.asarray(p,dtype=np.float32).reshape(-1)[:3] for p in fr] for fr in row.pose_pts],dtype=np.float32)
    left=np.asarray([[np.asarray(p,dtype=np.float32).reshape(-1)[:3] for p in fr] for fr in row.left_hand_pts],dtype=np.float32)
    right=np.asarray([[np.asarray(p,dtype=np.float32).reshape(-1)[:3] for p in fr] for fr in row.right_hand_pts],dtype=np.float32)
    indices=np.linspace(0,len(pose)-1,target).round().astype(int)
    pose=np.pad(pose[indices],((0,0),(0,max(0,33-pose.shape[1])),(0,0)))[:,:33,:]
    left=np.pad(left[indices],((0,0),(0,max(0,21-left.shape[1])),(0,0)))[:,:21,:]
    right=np.pad(right[indices],((0,0),(0,max(0,21-right.shape[1])),(0,0)))[:,:21,:]
    return np.concatenate([pose.reshape(target,-1),left.reshape(target,-1),right.reshape(target,-1)],axis=-1).astype(np.float32)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--target-frames',type=int,default=48)
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args()
    if args.target_frames<1:raise ValueError('--target-frames must be positive')
    OUT=args.output_dir if args.output_dir.is_absolute() else ROOT/args.output_dir
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(ROOT/'adapters/trivis_sequence/v3/trivis_text_sign_v3_manifest.csv')
    by_key=manifest.set_index('key')[['normalized_gloss_sequence','split_v3','group','view']].to_dict('index')
    count=0
    for shard_index,path in enumerate(sorted(glob.glob(str(DATA/'*.parquet')))):
        table=pq.read_table(path,columns=['pose_pts','left_hand_pts','right_hand_pts','key'])
        df=table.to_pandas()
        features=[];targets=[];keys=[];split=[]
        for _,row in df.iterrows():
            meta=by_key.get(row.key)
            if meta is None:continue
            features.append(pose_flat(row,target=args.target_frames));targets.append(str(meta['normalized_gloss_sequence']));keys.append(row.key);split.append(meta['split_v3'])
        np.savez_compressed(OUT/f'shard_{shard_index:05d}.npz',features=np.asarray(features,dtype=np.float32),targets=np.asarray(targets,dtype='U'),keys=np.asarray(keys,dtype='U'),splits=np.asarray(split,dtype='U'))
        count+=len(features)
        if shard_index%20==0:print(json.dumps({'shard':shard_index,'rows_cached':count}),flush=True)
    summary={'shards':len(sorted(glob.glob(str(DATA/'*.parquet')))),'rows_cached':count,'target_frames':args.target_frames,'feature_dim':225,'out_dir':str(OUT.relative_to(ROOT))}
    (OUT/'ctc_shard_cache_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
