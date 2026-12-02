#!/usr/bin/env python3
"""
src/datasets/prepare_skeleton_islr.py
Builds a signer-independent ISLR manifest from Multi-VSL-front-skeleton (data/signer*/*.npz).
Splits strictly by signer_id:
  train: signer01..signer22
  val:   signer23..signer26
  test:  signer27..signer30
"""

import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
SKEL_ROOT = ROOT / "VSL_Dataset" / "Multi-VSL-front-skeleton" / "data"
OUT_CSV = ROOT / "data" / "processed" / "skeleton_islr_manifest.csv"
STATS_CSV = ROOT / "reports" / "skeleton_split_statistics.csv"


def main(top_k_classes: int = 100):
    rows = []
    for signer_dir in sorted(SKEL_ROOT.glob("signer*")):
        if not signer_dir.is_dir():
            continue
        signer_id = signer_dir.name
        m_num = re.search(r"(\d+)$", signer_id)
        s_num = int(m_num.group(1)) if m_num else 0
        if s_num <= 22:
            split = "train"
        elif s_num <= 26:
            split = "val"
        else:
            split = "test"

        for npz_path in signer_dir.glob("*.npz"):
            stem = npz_path.stem
            # trailing _<clip_index>
            m_cls = re.search(r"_(\d+)$", stem)
            if not m_cls:
                continue
            raw_cls = int(m_cls.group(1))
            rows.append({
                "sample_id": f"MultiVSL_Skel:{signer_id}:{stem}",
                "dataset_id": "Multi-VSL-front-skeleton",
                "signer_id": signer_id,
                "skeleton_path": str(npz_path.relative_to(ROOT)),
                "raw_class_id": raw_cls,
                "split": split,
            })

    df = pd.DataFrame(rows)
    # Keep top_k_classes that appear in all 3 splits
    tr_c = set(df[df["split"] == "train"]["raw_class_id"])
    va_c = set(df[df["split"] == "val"]["raw_class_id"])
    te_c = set(df[df["split"] == "test"]["raw_class_id"])
    common = tr_c & va_c & te_c
    counts = df[df["raw_class_id"].isin(common)]["raw_class_id"].value_counts()
    selected = sorted(counts.head(top_k_classes).index.tolist())

    df = df[df["raw_class_id"].isin(selected)].copy()
    c2i = {c: i for i, c in enumerate(selected)}
    df["class_id"] = df["raw_class_id"].map(c2i)

    # Assert 0 signer overlap
    s_tr = set(df[df["split"] == "train"]["signer_id"])
    s_va = set(df[df["split"] == "val"]["signer_id"])
    s_te = set(df[df["split"] == "test"]["signer_id"])
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    stats = df.groupby("split").agg(
        samples=("sample_id", "count"),
        classes=("class_id", "nunique"),
        signers=("signer_id", "nunique"),
    ).reset_index()
    stats.to_csv(STATS_CSV, index=False)
    print(f"[Skeleton ISLR] Saved {len(df)} samples, {len(selected)} classes -> {OUT_CSV}")
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
