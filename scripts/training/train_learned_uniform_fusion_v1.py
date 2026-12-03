#!/usr/bin/env python3
"""Learned gated RGB + uniform Pose TCN fusion on VieSign fixed split."""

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
from torch.utils.data import DataLoader, TensorDataset

from scripts.training.train_pose_temporal_uniform_v4 import load_features

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'data/processed/skeleton_viesign10k/skeleton_viesign10k_manifest.csv'
RGB_CACHE=ROOT/'data/processed/fusion_feature_cache.pt'
POSE_CHECKPOINTS=[ROOT/'research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed42_best.pt',ROOT/'research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed123_best.pt']
OUT_DIR=ROOT/'research_checkpoints/learned_uniform_fusion_v1';REPORT_DIR=ROOT/'research_reports/learned_uniform_fusion_v1'


class GatedFusion(nn.Module):
    def __init__(self,d_rgb=512,d_pose=256,num_classes=420):
        super().__init__()
        self.rgb_proj=nn.Sequential(nn.Linear(d_rgb,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(0.3))
        self.pose_proj=nn.Sequential(nn.Linear(d_pose,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(0.3))
        self.gate=nn.Sequential(nn.Linear(512,256),nn.GELU(),nn.Linear(256,1),nn.Sigmoid())
        self.head=nn.Parameter(torch.randn(num_classes,512)*0.02)
    def forward(self,rgb,pose):
        r=self.rgb_proj(rgb);p=self.pose_proj(pose);g=self.gate(torch.cat([r,p],dim=-1));fused=torch.cat([g*r+(1-g)*p,r+p],dim=-1);fused=F.normalize(fused,dim=-1);head=F.normalize(self.head,dim=-1);return 16.0*fused@head.t()


def metrics(probabilities,labels):
    predictions=probabilities.argmax(dim=1);top=probabilities.topk(5,dim=1).indices
    _,_,macro_f1,_=precision_recall_fscore_support(labels.numpy(),predictions.numpy(),average='macro',zero_division=0)
    return {'top1':round(float((predictions==labels).float().mean()),6),'top3':round(float((top[:,:3]==labels[:,None]).any(dim=1).float().mean()),6),'top5':round(float((top==labels[:,None]).any(dim=1).float().mean()),6),'macro_f1':round(float(macro_f1),6)}


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def collect_pose_features(df,device):
    features=[]
    for path in POSE_CHECKPOINTS:
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        model=__import__('train_pose_temporal_transformer',fromlist=['PoseTemporalTCN']).PoseTemporalTCN(num_classes=420).to(device)
        model.load_state_dict(checkpoint['model_state_dict']);model.eval();parts=[]
        x=load_features(df)
        with torch.inference_mode():
            for start in range(0,len(x),256):parts.append(model.extract_features(x[start:start+256].to(device)).float().cpu()) if hasattr(model,'extract_features') else parts.append(model(x[start:start+256].to(device)).float().cpu())
        features.append(torch.cat(parts))
    return torch.stack(features).mean(dim=0)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=42);parser.add_argument('--epochs',type=int,default=50);parser.add_argument('--patience',type=int,default=10);parser.add_argument('--batch-size',type=int,default=64);parser.add_argument('--test',action='store_true');args=parser.parse_args()
    torch.manual_seed(args.seed);np.random.seed(args.seed);torch.cuda.manual_seed_all(args.seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest=pd.read_csv(MANIFEST);rgb=torch.load(RGB_CACHE,map_location='cpu',weights_only=False);rgb_feats=rgb['rgb_feats'];labels=rgb['labels'].long();splits=np.asarray(rgb['splits'])
    tr_mask=torch.from_numpy(splits=='train');va_mask=torch.from_numpy(splits=='val');te_mask=torch.from_numpy(splits=='test')

    pose_feature_matrix=[]
    for checkpoint_path in POSE_CHECKPOINTS:
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        model=__import__('train_pose_temporal_transformer',fromlist=['PoseTemporalTCN']).PoseTemporalTCN(num_classes=420).to(device);model.load_state_dict(checkpoint['model_state_dict']);model.eval()
        logits=[]
        x=load_features(manifest)
        with torch.inference_mode():
            for start in range(0,len(x),256):logits.append(model(x[start:start+256].to(device)).float().cpu())
        pose_feature_matrix.append(torch.cat(logits))
    pose_logits=torch.stack(pose_feature_matrix).mean(dim=0)

    rgb_tr=rgb_feats[tr_mask];pose_tr=pose_logits[tr_mask];ytr=labels[tr_mask];rgb_va=rgb_feats[va_mask];pose_va=pose_logits[va_mask];yva=labels[va_mask]
    loader=DataLoader(TensorDataset(rgb_tr,pose_tr,ytr),batch_size=args.batch_size,shuffle=True)
    model=GatedFusion(d_rgb=rgb_tr.shape[-1],d_pose=pose_tr.shape[-1]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    counts=torch.bincount(ytr,minlength=420).float().clamp_min(1);prior=torch.log(counts).to(device)
    OUT_DIR.mkdir(parents=True,exist_ok=True);REPORT_DIR.mkdir(parents=True,exist_ok=True);best_path=OUT_DIR/f'gated_uniform_fusion_seed{args.seed}_best.pt'
    best_score=-1;stale=0;history=[];started=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train();loss_sum=0
        for rgb_batch,pose_batch,ybatch in loader:
            rgb_batch=rgb_batch.to(device);pose_batch=pose_batch.to(device);ybatch=ybatch.to(device);optimizer.zero_grad(set_to_none=True);logits=model(rgb_batch,pose_batch);loss=F.cross_entropy(logits+prior[None,:],ybatch,label_smoothing=0.05);loss.backward();optimizer.step();loss_sum+=float(loss.detach())*len(ybatch)
        scheduler.step();model.eval()
        with torch.inference_mode():val_logits=model(rgb_va.to(device),pose_va.to(device)).float().cpu()
        val_metrics=metrics(val_logits.softmax(dim=1),yva);score=0.5*val_metrics['top1']+0.5*val_metrics['macro_f1'];history.append({'epoch':epoch,'train_loss':loss_sum/len(ytr),'validation':val_metrics,'validation_score':round(score,6)});print(json.dumps(history[-1],ensure_ascii=False),flush=True)
        if score>best_score:
            best_score=score;stale=0;torch.save({'architecture':'learned gated RGB + uniform Pose TCN','seed':args.seed,'epoch':epoch,'model_state_dict':model.state_dict(),'val_metrics':val_metrics,'validation_score':score},best_path)
        else:
            stale+=1
        if stale>=args.patience:break
    test_metrics=None
    if args.test:
        rgb_te=rgb_feats[te_mask];pose_te=pose_logits[te_mask];yte=labels[te_mask];model.load_state_dict(torch.load(best_path,map_location='cpu',weights_only=False)['model_state_dict']);model.eval()
        with torch.inference_mode():te_logits=model(rgb_te.to(device),pose_te.to(device)).float().cpu()
        test_metrics=metrics(te_logits.softmax(dim=1),yte)
    best=torch.load(best_path,map_location='cpu',weights_only=False);result={'architecture':'Learned gated RGB + 2-seed uniform Pose TCN','seed':args.seed,'data':{'train':int(tr_mask.sum()),'validation':int(va_mask.sum()),'test':int(te_mask.sum()),'classes':420},'training':{'epochs_completed':len(history),'train_seconds':round(time.perf_counter()-started,2),'test_used_for_selection':False,'test_evaluated':args.test},'validation':best['val_metrics'],'validation_score':round(best_score,6),'test':test_metrics,'checkpoint':str(best_path.relative_to(ROOT)),'history':history};report=REPORT_DIR/f'gated_uniform_fusion_seed{args.seed}.json';report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='history'},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
