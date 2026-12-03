#!/usr/bin/env python3
"""Per-signer/per-class/per-frequency report for uniform RGB+Pose ensemble."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support

from scripts.evaluation.evaluate_uniform_pose_rgb_ensemble import collect_pose_logits
from scripts.training.train_pose_temporal_uniform_v4 import load_features

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'data/processed/skeleton_viesign10k/skeleton_viesign10k_manifest.csv'
ISLR=ROOT/'data/processed/islr_manifest.csv'
RGB_CACHE=ROOT/'data/processed/fusion_feature_cache.pt'
OUT=ROOT/'research_reports/uniform_pose_rgb_ensemble/detailed_eval.json'


def main():
    rgb_weight=0.60
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    skeleton=pd.read_csv(MANIFEST)
    source=pd.read_csv(ISLR)
    signer_map=source[['sample_id','signer_id']].drop_duplicates()
    test_skeleton=skeleton[skeleton.split=='test'].reset_index(drop=True)
    test_skeleton=test_skeleton.merge(signer_map,on='sample_id',how='left')
    cache=torch.load(RGB_CACHE,map_location='cpu',weights_only=False)
    splits=np.asarray(cache['splits']); test_indices=np.flatnonzero(splits=='test')
    rgb=cache['rgb_logits'].float().softmax(dim=1)[test_indices]
    pose=collect_pose_logits(load_features(test_skeleton),device).softmax(dim=1)
    labels=cache['labels'][test_indices]
    probabilities=rgb_weight*rgb+(1-rgb_weight)*pose
    predictions=probabilities.argmax(dim=1).numpy(); y=labels.numpy()

    precision,recall,f1,support=precision_recall_fscore_support(y,predictions,labels=np.arange(420),zero_division=0)
    per_class={str(i):{'precision':round(float(precision[i]),6),'recall':round(float(recall[i]),6),'f1':round(float(f1[i]),6),'support':int(support[i])} for i in range(420)}

    rows=test_skeleton.copy(); rows['correct']=(predictions==y).astype(float)
    per_signer=rows.groupby('signer_id').agg(count=('correct','size'),accuracy=('correct','mean')).reset_index().to_dict('records')

    train_support=source[source.split=='train'].class_id.value_counts().to_dict()
    test_support=np.array([train_support.get(int(c),0) for c in y])
    rare_mask=test_support<=5
    rare_acc=float((predictions[rare_mask]==y[rare_mask]).mean())
    freq_acc=float((predictions[~rare_mask]==y[~rare_mask]).mean())

    result={'rgb_weight':rgb_weight,'pose_weight':0.4,'test_top1':round(float((predictions==y).mean()),6),'per_signer':per_signer,'rare_class_acc_le5':round(rare_acc,6),'frequent_class_acc_gt5':round(freq_acc,6),'per_class':per_class}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='per_class'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
