#!/usr/bin/env python3
"""Validation-tuned RGB + two-seed uniform Pose TCN ensemble."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support

from scripts.training.train_pose_temporal_uniform_v4 import load_features
from scripts.training.train_pose_temporal_transformer import PoseTemporalTCN

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/processed/skeleton_viesign10k/skeleton_viesign10k_manifest.csv"
RGB_CACHE = ROOT / "data/processed/fusion_feature_cache.pt"
POSE_CHECKPOINTS = [
    ROOT / "research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed42_best.pt",
    ROOT / "research_checkpoints/pose_temporal_uniform_v4/pose_temporal_uniform_v4_seed123_best.pt",
]
OUT_DIR = ROOT / "research_checkpoints/uniform_pose_rgb_ensemble"
REPORT_DIR = ROOT / "research_reports/uniform_pose_rgb_ensemble"


def metrics(probabilities, labels):
    predictions = probabilities.argmax(dim=1)
    top = probabilities.topk(5, dim=1).indices
    _, _, macro_f1, _ = precision_recall_fscore_support(labels.numpy(), predictions.numpy(), average="macro", zero_division=0)
    return {
        "top1": round(float((predictions == labels).float().mean()), 6),
        "top3": round(float((top[:, :3] == labels[:, None]).any(dim=1).float().mean()), 6),
        "top5": round(float((top == labels[:, None]).any(dim=1).float().mean()), 6),
        "macro_f1": round(float(macro_f1), 6),
    }


def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def collect_pose_logits(features, device):
    members=[]
    for checkpoint_path in POSE_CHECKPOINTS:
        checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
        model=PoseTemporalTCN(num_classes=420).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval(); logits=[]
        with torch.inference_mode():
            for start in range(0,len(features),256): logits.append(model(features[start:start+256].to(device)).float().cpu())
        members.append(torch.cat(logits))
    return torch.stack(members).mean(dim=0)


def main():
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest=pd.read_csv(MANIFEST)
    cache=torch.load(RGB_CACHE,map_location="cpu",weights_only=False)
    rgb_logits=cache["rgb_logits"].float()
    labels=cache["labels"].long()
    splits=np.asarray(cache["splits"])

    if not torch.equal(labels,torch.tensor(manifest["class_id"].astype(int).to_numpy(),dtype=torch.long)):
        raise ValueError("RGB cache labels do not align with skeleton manifest")

    val_indices=np.flatnonzero(splits=="val")
    test_indices=np.flatnonzero(splits=="test")
    val_features=load_features(manifest[manifest["split"]=="val"].reset_index(drop=True))
    test_features=load_features(manifest[manifest["split"]=="test"].reset_index(drop=True))

    val_pose_logits=collect_pose_logits(val_features,device)
    test_pose_logits=collect_pose_logits(test_features,device)

    val_labels=labels[val_indices]
    val_rgb=rgb_logits[val_indices].softmax(dim=1)
    val_pose=val_pose_logits.softmax(dim=1)

    sweep=[]
    for rgb_weight in np.linspace(0.0,1.0,21):
        probabilities=float(rgb_weight)*val_rgb+(1.0-float(rgb_weight))*val_pose
        result=metrics(probabilities,val_labels)
        score=0.5*result["top1"]+0.5*result["macro_f1"]
        sweep.append({"rgb_weight":round(float(rgb_weight),4),"metrics":result,"score":round(score,6)})
    selected=max(sweep,key=lambda x:x["score"])
    rgb_weight=selected["rgb_weight"]

    test_probabilities=rgb_weight*rgb_logits[test_indices].softmax(dim=1)+(1-rgb_weight)*test_pose_logits.softmax(dim=1)
    test_metrics=metrics(test_probabilities,labels[test_indices])

    OUT_DIR.mkdir(parents=True,exist_ok=True);REPORT_DIR.mkdir(parents=True,exist_ok=True)
    frozen={"architecture":"two-seed uniform Pose TCN + RGB logits","rgb_weight":rgb_weight,"pose_weight":1-rgb_weight,"pose_checkpoints":[str(p.relative_to(ROOT)) for p in POSE_CHECKPOINTS],"rgb_cache":str(RGB_CACHE.relative_to(ROOT)),"test_not_used_for_selection":True}
    checkpoint=OUT_DIR/"uniform_pose_rgb_ensemble_seed12342.pt"
    torch.save(frozen,checkpoint)

    result={"selection":{"criterion":"0.5 val top1 + 0.5 val macro_f1","rgb_weight":rgb_weight,"pose_weight":1-rgb_weight,"test_used_for_selection":False},"validation_sweep":sweep,"validation":selected,"test":test_metrics,"checkpoint":str(checkpoint.relative_to(ROOT)),"checkpoint_sha256":sha256(checkpoint)}
    report=REPORT_DIR/"uniform_pose_rgb_ensemble.json"
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
