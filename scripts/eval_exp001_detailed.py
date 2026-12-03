#!/usr/bin/env python3
"""
scripts/eval_exp001_detailed.py
Evaluates checkpoints_combined_resnet50/sign_model_best.pt on VSL_Dataset/combined/test_manifest.csv
to produce per-class metrics, confusion matrix, most-confused pairs, and per-source breakdown.
"""

import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.training.train_sign_recognition_model import TransferVSLClassifier, sample_video_frames

COMB_DIR = ROOT / "VSL_Dataset" / "combined"
CKPT_PATH = ROOT / "checkpoints_combined_resnet50" / "sign_model_best.pt"
REPORTS_DIR = ROOT / "reports"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_csv(COMB_DIR / "test_manifest.csv")
    with open(COMB_DIR / "class_to_idx.json", "r", encoding="utf-8") as f:
        c2i = json.load(f)
    idx_to_class = {v: k for k, v in c2i.items()}
    num_classes = len(c2i)

    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    model = TransferVSLClassifier(num_classes=num_classes, backbone="resnet50", freeze_backbone=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    y_true, y_pred, top3_hits, top5_hits = [], [], 0, 0
    with torch.no_grad():
        for _, row in test_df.iterrows():
            vp = str(ROOT / str(row["video_path"]))
            frames = sample_video_frames(vp, num_frames=16, frame_size=224, is_train=False).astype(np.float32)
            frames = (frames / 255.0 - mean) / std
            x = torch.tensor(frames, dtype=torch.float32).permute(0, 3, 1, 2).unsqueeze(0).to(device)
            logits = model(x)
            top5 = torch.topk(logits, k=5, dim=1).indices[0].cpu().tolist()
            true_idx = int(row["label_idx"])
            pred_idx = top5[0]
            y_true.append(true_idx)
            y_pred.append(pred_idx)
            if true_idx in top5[:3]:
                top3_hits += 1
            if true_idx in top5:
                top5_hits += 1

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    top1 = float((y_true == y_pred).mean())
    top3 = float(top3_hits / len(y_true))
    top5 = float(top5_hits / len(y_true))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=0
    )
    per_class_df = pd.DataFrame({
        "class_id": list(range(num_classes)),
        "gloss": [idx_to_class[i] for i in range(num_classes)],
        "support": sup,
        "precision": np.round(prec, 4),
        "recall": np.round(rec, 4),
        "f1": np.round(f1, 4),
    })
    per_class_df.to_csv(REPORTS_DIR / "exp001_per_class_metrics.csv", index=False)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    pd.DataFrame(cm).to_csv(REPORTS_DIR / "exp001_confusion_matrix.csv", index=False)

    # Top confused pairs (off-diagonal)
    confused = Counter()
    for t, p in zip(y_true, y_pred):
        if t != p:
            confused[(idx_to_class[int(t)], idx_to_class[int(p)])] += 1

    # Per-source accuracy
    test_df["pred_idx"] = y_pred
    test_df["correct"] = (y_true == y_pred)
    source_acc = test_df.groupby("source")["correct"].agg(["count", "mean"]).reset_index()

    summary = {
        "test_samples": len(y_true),
        "top1": round(top1, 4),
        "top3": round(top3, 4),
        "top5": round(top5, 4),
        "macro_precision": round(float(prec.mean()), 4),
        "macro_recall": round(float(rec.mean()), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "top_confused_pairs": [[a, b, c] for (a, b), c in confused.most_common(10)],
        "per_source_acc": source_acc.to_dict(orient="records"),
    }
    (REPORTS_DIR / "exp001_eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
