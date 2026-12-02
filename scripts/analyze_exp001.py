#!/usr/bin/env python3
"""
scripts/analyze_exp001.py
Read-only validation and analysis of EXP001 (checkpoints_combined_resnet50).
Does NOT modify any datasets, splits, or checkpoints.
"""

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
COMB_DIR = ROOT / "VSL_Dataset" / "combined"
ISLR_MANIFEST = ROOT / "data" / "processed" / "islr_manifest.csv"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = Path("/home/embiekhochiu/.gemini/antigravity/brain/509d8951-ab2a-46c2-9839-0b4b336d423a/.system_generated/tasks/task-104.log")


def check_provenance():
    islr = pd.read_csv(ISLR_MANIFEST)
    tr = pd.read_csv(COMB_DIR / "train_manifest.csv")
    va = pd.read_csv(COMB_DIR / "val_manifest.csv")
    te = pd.read_csv(COMB_DIR / "test_manifest.csv")

    islr_paths = set(islr["video_path"].dropna())
    comb_paths = set(tr["video_path"]) | set(va["video_path"]) | set(te["video_path"])
    exact_match = (islr_paths == comb_paths) and (len(islr) == len(tr) + len(va) + len(te))

    tr_c = set(tr["gloss"])
    va_c = set(va["gloss"])
    te_c = set(te["gloss"])
    unseen_val = sorted(va_c - tr_c)
    unseen_test = sorted(te_c - tr_c)

    # Check signer overlap where signer_id is known (VieSign-10K)
    def get_signers(df):
        if "signer_id" not in df.columns:
            return set()
        s = df["signer_id"].dropna().astype(str)
        return set(s[~s.isin(["", "nan", "None", "signconnect_unknown", "unknown"])])

    tr_s, va_s, te_s = get_signers(tr), get_signers(va), get_signers(te)

    summary = {
        "islr_total": len(islr),
        "combined_total": len(tr) + len(va) + len(te),
        "exact_sample_match": exact_match,
        "train_samples": len(tr),
        "val_samples": len(va),
        "test_samples": len(te),
        "train_classes": len(tr_c),
        "val_classes": len(va_c),
        "test_classes": len(te_c),
        "unseen_val_classes": len(unseen_val),
        "unseen_test_classes": len(unseen_test),
        "train_sources": tr["source"].value_counts().to_dict(),
        "val_sources": va["source"].value_counts().to_dict(),
        "test_sources": te["source"].value_counts().to_dict(),
        "known_signer_overlap_tr_va": len(tr_s & va_s),
        "known_signer_overlap_tr_te": len(tr_s & te_s),
        "known_signer_overlap_va_te": len(va_s & te_s),
    }
    print("=== PROVENANCE & SPLIT SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def plot_training_curves():
    if not LOG_PATH.exists():
        print("Log file not found:", LOG_PATH)
        return
    text = LOG_PATH.read_text(encoding="utf-8", errors="ignore")
    pat = re.compile(
        r"Epoch \[(\d+)/(\d+)\] Train Loss: ([\d.]+) \| Train Acc: ([\d.]+)% \| Val Loss: ([\d.]+) \| Val Acc: ([\d.]+)%"
    )
    rows = []
    for m in pat.finditer(text):
        rows.append({
            "epoch": int(m.group(1)),
            "train_loss": float(m.group(3)),
            "train_acc": float(m.group(4)),
            "val_loss": float(m.group(5)),
            "val_acc": float(m.group(6)),
        })
    if not rows:
        print("No epoch rows parsed from log.")
        return
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "exp001_training_log.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(df["epoch"], df["train_loss"], marker="o", label="Train Loss")
    ax1.plot(df["epoch"], df["val_loss"], marker="s", label="Val Loss")
    ax1.set_title("EXP001 Loss Curve (ResNet50+BiGRU)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CrossEntropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(df["epoch"], df["train_acc"], marker="o", label="Train Acc (%)")
    ax2.plot(df["epoch"], df["val_acc"], marker="s", label="Val Acc (%)")
    ax2.set_title("EXP001 Accuracy Curve (420 Classes)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_png = REPORTS_DIR / "exp001_training_curves.png"
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"Saved training curves to {out_png} ({len(df)} logged checkpoints)")


if __name__ == "__main__":
    check_provenance()
    plot_training_curves()
