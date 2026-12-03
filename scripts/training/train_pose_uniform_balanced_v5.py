#!/usr/bin/env python3
"""Balanced uniform Pose TCN v5: sampler vs balanced-softmax, validation-only selection."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler

from scripts.training.train_pose_temporal_transformer import PoseTemporalTCN
from scripts.training.train_pose_temporal_uniform_v4 import load_features

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'data/processed/skeleton_viesign10k/skeleton_viesign10k_manifest.csv'
OUT_DIR=ROOT/'research_checkpoints/pose_uniform_balanced_v5';REPORT_DIR=ROOT/'research_reports/pose_uniform_balanced_v5'


def metrics(probabilities,labels):
    predictions=probabilities.argmax(dim=1);top=probabilities.topk(5,dim=1).indices
    _,_,macro_f1,_=precision_recall_fscore_support(labels.numpy(),predictions.numpy(),average='macro',zero_division=0)
    return {'top1':round(float((predictions==labels).float().mean()),6),'top3':round(float((top[:,:3]==labels[:,None]).any(dim=1).float().mean()),6),'top5':round(float((top==labels[:,None]).any(dim=1).float().mean()),6),'macro_f1':round(float(macro_f1),6)}

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=42);parser.add_argument('--epochs',type=int,default=50);parser.add_argument('--patience',type=int,default=10);parser.add_argument('--batch-size',type=int,default=64);parser.add_argument('--mode',choices=('sampler','balanced_softmax'),default='balanced_softmax');parser.add_argument('--test',action='store_true');args=parser.parse_args()
    torch.manual_seed(args.seed);np.random.seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df=pd.read_csv(MANIFEST);tr=df[df.split=='train'].reset_index(drop=True);va=df[df.split=='val'].reset_index(drop=True);te=df[df.split=='test'].reset_index(drop=True)
    xtr=load_features(tr);ytr=torch.tensor(tr.class_id.astype(int).to_numpy(),dtype=torch.long);xva=load_features(va);yva=torch.tensor(va.class_id.astype(int).to_numpy(),dtype=torch.long)
    counts=torch.bincount(ytr,minlength=420).float().clamp_min(1)
    if args.mode=='sampler':
        weights=(1.0/counts[ytr]).numpy();sampler=WeightedRandomSampler(weights,len(weights),replacement=True);loader=DataLoader(TensorDataset(xtr,ytr),batch_size=args.batch_size,sampler=sampler)
    else:
        loader=DataLoader(TensorDataset(xtr,ytr),batch_size=args.batch_size,shuffle=True)
    model=PoseTemporalTCN(num_classes=420).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-3);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    OUT_DIR.mkdir(parents=True,exist_ok=True);REPORT_DIR.mkdir(parents=True,exist_ok=True);best_path=OUT_DIR/f"pose_uniform_v5_{args.mode}_seed{args.seed}_best.pt"
    best_score=-1;stale=0;history=[]
    started=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train();loss_sum=0
        for xb,yb in loader:
            xb=xb.to(device,non_blocking=True);yb=yb.to(device,non_blocking=True);optimizer.zero_grad(set_to_none=True)
            logits=model(xb)
            if args.mode=='balanced_softmax':loss=F.cross_entropy(logits+torch.log(counts).to(device)[None,:],yb,label_smoothing=0.05)
            else:loss=F.cross_entropy(logits,yb,label_smoothing=0.05)
            loss.backward();optimizer.step();loss_sum+=float(loss.detach())*len(yb)
        scheduler.step();model.eval()
        with torch.inference_mode():val_logits=model(xva.to(device)).float().cpu()
        val_metrics=metrics(val_logits.softmax(dim=1),yva);score=0.5*val_metrics['top1']+0.5*val_metrics['macro_f1'];history.append({'epoch':epoch,'train_loss':loss_sum/len(ytr),'validation':val_metrics,'validation_score':round(score,6)});print(json.dumps(history[-1],ensure_ascii=False),flush=True)
        if score>best_score:
            best_score=score;stale=0;torch.save({'architecture':f'Pose Temporal TCN uniform v5 {args.mode}','seed':args.seed,'epoch':epoch,'model_state_dict':model.state_dict(),'val_metrics':val_metrics,'validation_score':score},best_path)
        else:
            stale+=1
        if stale>=args.patience:break
    test_metrics=None
    if args.test:
        xt=load_features(te);yt=torch.tensor(te.class_id.astype(int).to_numpy(),dtype=torch.long);model.load_state_dict(torch.load(best_path,map_location='cpu',weights_only=False)['model_state_dict']);model.eval();parts=[]
        with torch.inference_mode():
            for start in range(0,len(xt),256):parts.append(model(xt[start:start+256].to(device)).float().cpu())
        test_metrics=metrics(torch.cat(parts).softmax(dim=1),yt)
    best=torch.load(best_path,map_location='cpu',weights_only=False)
    result={'architecture':f'Uniform Pose TCN v5 {args.mode}','mode':args.mode,'seed':args.seed,'data':{'train':len(tr),'validation':len(va),'test':len(te),'classes':420},'training':{'epochs_completed':len(history),'train_seconds':round(time.perf_counter()-started,2),'test_used_for_selection':False,'test_evaluated':args.test},'validation':best['val_metrics'],'validation_score':round(best_score,6),'test':test_metrics,'checkpoint':str(best_path.relative_to(ROOT),'utf-8') if False else str(best_path.relative_to(ROOT)),'checkpoint_sha256':sha256(best_path),'history':history}
    report=REPORT_DIR/f"pose_uniform_v5_{args.mode}_seed{args.seed}.json";report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='history'},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
