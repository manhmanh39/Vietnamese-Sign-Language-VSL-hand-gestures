#!/usr/bin/env python3
"""Compact CTC continuous-sign pilot from TriViS pose sequences."""

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'adapters/trivis_sequence/v3/trivis_text_sign_v3_manifest.csv'
OUT_DIR=ROOT/'research_checkpoints/trivis_ctc';REPORT_DIR=ROOT/'research_reports/trivis_ctc'


def flatten_pose(row, target_frames=64):
    pose=np.asarray([[np.asarray(p,dtype=np.float32).reshape(-1)[:3] for p in frame] for frame in row['pose_pts']],dtype=np.float32)
    left=np.asarray([[np.asarray(p,dtype=np.float32).reshape(-1)[:3] for p in frame] for frame in row['left_hand_pts']],dtype=np.float32)
    right=np.asarray([[np.asarray(p,dtype=np.float32).reshape(-1)[:3] for p in frame] for frame in row['right_hand_pts']],dtype=np.float32)
    pose_conf=np.asarray([[float(c) for c in conf] for conf in row['pose_conf']],dtype=np.float32).reshape(len(pose),-1,1)
    left_conf=np.asarray([[float(c) for c in conf] for conf in row['left_hand_conf']],dtype=np.float32).reshape(len(left),-1,1)
    right_conf=np.asarray([[float(c) for c in conf] for conf in row['right_hand_conf']],dtype=np.float32).reshape(len(right),-1,1)
    pose=np.concatenate([pose,pose_conf[:,:,:1]],axis=-1)
    left=np.concatenate([left,left_conf[:,:,:1]],axis=-1)
    right=np.concatenate([right,right_conf[:,:,:1]],axis=-1)
    pose=np.pad(pose,((0,0),(0,0),(0,max(0,4-pose.shape[-1]))))[:,:,:4]
    left=np.pad(left,((0,0),(0,0),(0,max(0,4-left.shape[-1]))))[:,:,:4]
    right=np.pad(right,((0,0),(0,0),(0,max(0,4-right.shape[-1]))))[:,:,:4]
    pose=pose[:,:33,:];left=left[:,:21,:];right=right[:,:21,:]
    flat=np.concatenate([pose.reshape(len(pose),-1),left.reshape(len(left),-1),right.reshape(len(right),-1)],axis=-1)
    indices=np.linspace(0,len(flat)-1,target_frames).round().astype(int)
    return flat[indices].astype(np.float32)


class PoseCTC(nn.Module):
    def __init__(self,num_tokens):
        super().__init__()
        input_dim=(33+21+21)*4
        self.proj=nn.Sequential(nn.Linear(input_dim,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(0.2))
        self.temporal=nn.Sequential(nn.Conv1d(256,256,5,padding=2),nn.BatchNorm1d(256),nn.GELU(),nn.Dropout(0.2),nn.Conv1d(256,256,3,padding=2),nn.BatchNorm1d(256),nn.GELU())
        self.classifier=nn.Linear(256,num_tokens)
    def forward(self,x):
        x=self.proj(x).transpose(1,2);x=self.temporal(x).transpose(1,2);return self.classifier(x)


def levenshtein(pred,target):
    prev=list(range(len(target)+1))
    for i,p in enumerate(pred,1):
        cur=[i]
        for j,t in enumerate(target,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(p!=t)))
        prev=cur
    return prev[-1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=42);parser.add_argument('--epochs',type=int,default=10);parser.add_argument('--batch-size',type=int,default=16);args=parser.parser_args() if False else parser.parse_args()
    torch.manual_seed(args.seed);np.random.seed(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest=pd.read_csv(MANIFEST)
    train=manifest[manifest.split_v3=='train'].copy().head(1000).reset_index(drop=True)
    val=manifest[manifest.split_v3=='validation'].copy().head(250).reset_index(drop=True)
    vocab=['<blank>']+sorted({g for seq in manifest.normalized_gloss_sequence for g in str(seq).split(' | ') if g})
    token_to_idx={g:i for i,g in enumerate(vocab)}

    def load_rows(frame):
        features=[];targets=[]
        for _,row in frame.iterrows():
            found=None
            key=row.key
            shard_index=int(row.shard)
            shard=sorted(glob.glob(str(ROOT/'VSL_Dataset/TriViS-MediaPipe/data/*.parquet')))[shard_index]
            table=pq.read_table(shard,columns=['pose_pts','pose_conf','left_hand_pts','left_hand_conf','right_hand_pts','right_hand_conf','key'])
            match=table.to_pandas().query('key == @key')
            if not match.empty:
                found=match.iloc[0].to_dict()
            if found is None:
                continue
            features.append(flatten_pose(found));targets.append([token_to_idx[g] for g in str(row.normalized_gloss_sequence).split(' | ') if g in token_to_idx])
        return features,targets

    xtr,ytr=load_rows(train);xva,yva=load_rows(val)
    model=PoseCTC(len(vocab)).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    OUT_DIR.mkdir(parents=True,exist_ok=True);REPORT_DIR.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    history=[]
    for epoch in range(1,args.epochs+1):
        model.train();total_loss=0
        order=np.random.permutation(len(xtr))
        for start in range(0,len(order),args.batch_size):
            batch=order[start:start+args.batch_size];lengths=[len(xtr[i]) for i in batch];max_len=max(lengths)
            xb=torch.zeros((len(batch),max_len,xtr[batch[0]].shape[-1]),dtype=torch.float32)
            for j,i in enumerate(batch):xb[j,:lengths[j]]=torch.from_numpy(xtr[i])
            target_lengths=torch.tensor([len(ytr[i]) for i in batch],dtype=torch.long);input_lengths=torch.tensor(lengths,dtype=torch.long)
            targets=torch.tensor([t for i in batch for t in ytr[i]],dtype=torch.long)
            logits=model(xb.to(device)).log_softmax(dim=-1).transpose(0,1)
            loss=F.ctc_loss(logits,targets.to(device),input_lengths.to(device),target_lengths.to(device),blank=0,zero_infinity=True)
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step();total_loss+=float(loss)*len(batch)
        model.eval();predictions=[];actual=[]
        with torch.inference_mode():
            for i in range(0,len(xva),args.batch_size):
                batch=xva[i:i+args.batch_size];max_len=max(len(x) for x in batch);xb=torch.zeros((len(batch),max_len,batch[0].shape[-1]),dtype=torch.float32)
                for j,x in enumerate(batch):xb[j,:len(x)]=torch.from_numpy(x)
                logits=model(xb.to(device)).argmax(-1).cpu().numpy()
                for row,target in zip(logits,yva[i:i+args.batch_size]):
                    seq=[];previous=-1
                    for token in row:
                        if int(token)!=previous and int(token)!=0:seq.append(int(token))
                        previous=int(token)
                    predictions.append(seq);actual.append(target)
        ger=sum(levenshtein(p,a) for p,a in zip(predictions,actual))/sum(len(a) for a in actual);history.append({'epoch':epoch,'train_loss':total_loss/len(xtr),'val_gloss_error_rate':round(ger,6)});print(json.dumps(history[-1]),flush=True)
    result={'architecture':'TriViS 64-frame pose TCN CTC','seed':args.seed,'train_sequences':len(xtr),'validation_sequences':len(xva),'gloss_tokens':len(vocab)-1,'input_shape':'64 x (33+21+21)*4','final_val_gloss_error_rate':history[-1]['val_gloss_error_rate'],'train_seconds':round(time.perf_counter()-started,2),'history':history}
    ckpt=OUT_DIR/f'trivis_ctc_seed{args.seed}.pt';torch.save({'model_state_dict':model.state_dict(),'vocab':vocab,'config':{'target_frames':64}},ckpt)
    report=REPORT_DIR/f'trivis_ctc_seed{args.seed}.json';report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
