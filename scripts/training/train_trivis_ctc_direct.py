#!/usr/bin/env python3
"""Direct 100-sequence TriViS pose CTC pilot."""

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
SHARDS=sorted(glob.glob(str(ROOT/'VSL_Dataset/TriViS-MediaPipe/data/*.parquet')))
OUT=ROOT/'research_checkpoints/trivis_ctc_direct/trivis_ctc_direct_seed42.pt'
REPORT=ROOT/'research_reports/trivis_ctc_direct/trivis_ctc_direct_seed42.json'


def pose_flat(row,target=48):
    pose=[]
    for fr in row.get('pose_pts', []) if isinstance(row, dict) else row.pose_pts:
        pose.append(np.asarray([np.asarray(p,dtype=np.float32).reshape(-1)[:3] for p in fr],dtype=np.float32).reshape(-1,3))
    left=[]
    for fr in (row.get('left_hand_pts', []) if isinstance(row, dict) else row.left_hand_pts):
        left.append(np.asarray([np.asarray(p,dtype=np.float32).reshape(-1)[:3] for p in fr],dtype=np.float32).reshape(-1,3))
    right=[]
    for fr in (row.get('right_hand_pts', []) if isinstance(row, dict) else row.right_hand_pts):
        right.append(np.asarray([np.asarray(p,dtype=np.float32).reshape(-1)[:3] for p in fr],dtype=np.float32).reshape(-1,3))
    pose=np.asarray(pose,dtype=np.float32);left=np.asarray(left,dtype=np.float32);right=np.asarray(right,dtype=np.float32)
    indices=np.linspace(0,len(pose)-1,target).round().astype(int)
    pose=pose[indices];left=left[indices];right=right[indices]
    pose=np.pad(pose,((0,0),(0,max(0,33-pose.shape[1])),(0,0)))[:,:33]
    left=np.pad(left,((0,0),(0,max(0,21-left.shape[1])),(0,0)))[:,:21]
    right=np.pad(right,((0,0),(0,max(0,21-right.shape[1])),(0,0)))[:,:21]
    return np.concatenate([pose.reshape(target,-1),left.reshape(target,-1),right.reshape(target,-1)],axis=-1).astype(np.float32)


class CTCModel(nn.Module):
    def __init__(self,num_tokens):
        super().__init__();self.project=nn.Sequential(nn.Linear(225,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(0.1));self.conv=nn.Sequential(nn.Conv1d(256,256,5,padding=2),nn.BatchNorm1d(256),nn.GELU(),nn.Conv1d(256,256,3,padding=1),nn.GELU());self.head=nn.Linear(256,num_tokens)
    def forward(self,x):
        x=self.project(x).transpose(1,2);x=self.conv(x).transpose(1,2);return self.head(x)


def lev(pred,target):
    prev=list(range(len(target)+1))
    for i,p in enumerate(pred,1):
        cur=[i]
        for j,t in enumerate(target,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(p!=t)))
        prev=cur
    return prev[-1]


def main():
    torch.manual_seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest=pd.read_csv(MANIFEST)
    train=manifest[manifest.split_v3=='train'].head(100).reset_index(drop=True)
    val=manifest[manifest.split_v3=='validation'].head(25).reset_index(drop=True)
    vocab=['<blank>']+sorted({g for seq in manifest.normalized_gloss_sequence for g in str(seq).split(' | ') if g})
    token={g:i for i,g in enumerate(vocab)}

    def load(frame):
        features=[];targets=[]
        for _,row in frame.iterrows():
            table=pq.read_table(SHARDS[int(row.shard)],columns=['pose_pts','left_hand_pts','right_hand_pts','key'])
            match=table.to_pandas().query('key == @row.key')
            if match.empty:continue
            features.append(pose_flat(match.iloc[0].to_dict()));targets.append([token[g] for g in str(row.normalized_gloss_sequence).split(' | ') if g in token])
        return features,targets
    xtr,ytr=load(train);xva,yva=load(val)
    model=CTCModel(len(vocab)).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    started=time.time();history=[]
    for epoch in range(1,6):
        model.train();loss_sum=0
        for i in range(0,len(xtr),8):
            batch=xtr[i:i+8];xb=torch.tensor(np.stack(batch),dtype=torch.float32).to(device);targets=torch.tensor([t for x in ytr[i:i+8] for t in x],dtype=torch.long).to(device);target_lengths=torch.tensor([len(x) for x in ytr[i:i+8]],dtype=torch.long);input_lengths=torch.full((len(batch),),xb.shape[1],dtype=torch.long)
            logits=model(xb).log_softmax(-1).transpose(0,1);loss=F.ctc_loss(logits,targets,input_lengths.to(device),target_lengths.to(device),blank=0,zero_infinity=True);optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();loss_sum+=float(loss)*len(batch)
        model.eval();pred=[];actual=[]
        with torch.inference_mode():
            for i in range(0,len(xva),8):
                batch=xva[i:i+8];xb=torch.tensor(np.stack(batch),dtype=torch.float32).to(device);tokens=model(xb).argmax(-1).cpu().numpy()
                for row,target in zip(tokens,yva[i:i+8]):
                    seq=[];previous=-1
                    for t in row:
                        if t!=previous and t!=0:seq.append(int(t))
                        previous=int(t)
                    pred.append(seq);actual.append(target)
        ger=sum(lev(p,a) for p,a in zip(pred,actual))/sum(len(a) for a in actual);history.append({'epoch':epoch,'train_loss':round(loss_sum/len(xtr),6),'val_gloss_error_rate':round(ger,6)});print(json.dumps(history[-1]),flush=True)
    OUT.parent.mkdir(parents=True,exist_ok=True);torch.save({'model_state_dict':model.state_dict(),'vocab':vocab,'target_frames':48},OUT)
    REPORT.parent.mkdir(parents=True,exist_ok=True);result={'architecture':'TriViS direct 48-frame pose CTC pilot','train_sequences':len(xtr),'validation_sequences':len(xva),'gloss_tokens':len(vocab)-1,'history':history,'final_val_gloss_error_rate':history[-1]['val_gloss_error_rate'],'train_seconds':round(time.time()-started,2),'checkpoint':str(OUT.relative_to(ROOT))};REPORT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
