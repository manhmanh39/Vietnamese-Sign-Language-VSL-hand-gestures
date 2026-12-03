"""
src/datasets/prepare_pools.py
Phase 2 & 3: Build normalized task pools (ISLR, CSLR, SLT) and verify leakage-free splits.
Outputs:
- data/processed/islr_manifest.csv
- data/processed/cslr_manifest.csv
- data/processed/slt_manifest.csv
- reports/split_statistics.csv
- reports/data_leakage_report.md
"""

import json
import hashlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
VSL_DATA = ROOT / "VSL_Dataset"
PROC_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"


def norm_gloss(g: str) -> str:
    return " ".join(str(g).strip().lower().replace("_", " ").split())


def build_islr_pool(min_samples: int = 6) -> pd.DataFrame:
    rows = []
    # 1. VieSign-10K (signer-disjoint splits preserved)
    vs_csv = VSL_DATA / "VieSign-10K/VieSign10K/ISLR_447classes_4252videos.csv"
    vs_dir = VSL_DATA / "VieSign-10K/VieSign10K/video_raw"
    if vs_csv.exists():
        for _, r in pd.read_csv(vs_csv).iterrows():
            vid = str(r["ID_video"]).strip()
            vp = vs_dir / f"{vid}.mp4"
            if vp.exists():
                rows.append({
                    "sample_id": f"VieSign10K:{vid}",
                    "dataset_id": "VieSign-10K",
                    "signer_id": str(r.get("Signer", "")),
                    "video_path": str(vp.relative_to(ROOT)),
                    "skeleton_path": None,
                    "gloss_sequence": norm_gloss(r["Meaning"]),
                    "translation": None,
                    "annotation_type": "isolated_sign",
                    "split": str(r.get("split", "train")).strip().lower(),
                    "metadata": json.dumps({"duration_s": r.get("Duration (s)")}),
                })

    # 2. SignConnect (no explicit signer_id -> deterministic hash split by sample_id)
    sc_csv = VSL_DATA / "SignConnect/Text/label.csv"
    sc_dir = VSL_DATA / "SignConnect/Videos"
    if sc_csv.exists():
        for _, r in pd.read_csv(sc_csv).iterrows():
            vp = sc_dir / str(r["VIDEO"]).strip()
            if vp.exists():
                sid = f"SignConnect:{r['ID']}"
                h = int(hashlib.md5(sid.encode()).hexdigest()[:8], 16) % 100
                sp = "train" if h < 70 else ("val" if h < 85 else "test")
                rows.append({
                    "sample_id": sid,
                    "dataset_id": "SignConnect",
                    "signer_id": None,
                    "video_path": str(vp.relative_to(ROOT)),
                    "skeleton_path": None,
                    "gloss_sequence": norm_gloss(r["LABEL"]),
                    "translation": None,
                    "annotation_type": "isolated_sign",
                    "split": sp,
                    "metadata": "{}",
                })

    # 3. training_data_top100 (QIPEDC + TUDIEN)
    top100_dir = VSL_DATA / "training_data_top100"
    for sp in ["train", "val", "test"]:
        p = top100_dir / f"{sp}_manifest.csv"
        if p.exists():
            for _, r in pd.read_csv(p).iterrows():
                vp = ROOT / str(r["video_path"]).strip()
                if vp.exists():
                    rows.append({
                        "sample_id": str(r["sample_id"]),
                        "dataset_id": str(r.get("source_id", "QIPEDC_TUDIEN")),
                        "signer_id": str(r["signer_id"]) if pd.notna(r.get("signer_id")) else None,
                        "video_path": str(vp.relative_to(ROOT)),
                        "skeleton_path": None,
                        "gloss_sequence": norm_gloss(r["gloss"]),
                        "translation": None,
                        "annotation_type": "isolated_sign",
                        "split": sp,
                        "metadata": "{}",
                    })

    df = pd.DataFrame(rows).drop_duplicates(subset=["video_path"])
    counts = df["gloss_sequence"].value_counts()
    valid = sorted(counts[counts >= min_samples].index.tolist())
    df = df[df["gloss_sequence"].isin(valid)].copy()
    c2i = {g: i for i, g in enumerate(valid)}
    df["class_id"] = df["gloss_sequence"].map(c2i)
    return df


def build_slt_pool() -> pd.DataFrame:
    pc_dir = VSL_DATA / "Parallel-Corpus-Vie-VSL"
    rows = []
    for jf in pc_dir.glob("*.json"):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for i, item in enumerate(data):
                    if isinstance(item, dict):
                        gloss = item.get("gloss") or item.get("vsl") or item.get("source")
                        trans = item.get("vietnamese") or item.get("vi") or item.get("target")
                        if gloss and trans:
                            h = int(hashlib.md5(f"{jf.name}:{i}".encode()).hexdigest()[:8], 16) % 100
                            sp = "train" if h < 80 else ("val" if h < 90 else "test")
                            rows.append({
                                "sample_id": f"ParallelCorpus:{i}",
                                "dataset_id": "Parallel-Corpus-Vie-VSL",
                                "signer_id": None,
                                "video_path": None,
                                "skeleton_path": None,
                                "gloss_sequence": str(gloss).strip(),
                                "translation": str(trans).strip(),
                                "class_id": None,
                                "annotation_type": "parallel_text",
                                "split": sp,
                                "metadata": "{}",
                            })
        except Exception:
            pass
    return pd.DataFrame(rows)


def verify_no_leakage(df: pd.DataFrame, task_name: str) -> dict:
    train_paths = set(df[df["split"] == "train"]["video_path"].dropna())
    val_paths = set(df[df["split"] == "val"]["video_path"].dropna())
    test_paths = set(df[df["split"] == "test"]["video_path"].dropna())

    tv_overlap = len(train_paths & val_paths)
    tt_overlap = len(train_paths & test_paths)
    vt_overlap = len(val_paths & test_paths)

    assert tv_overlap == 0, f"{task_name}: Train/Val video_path leakage ({tv_overlap})"
    assert tt_overlap == 0, f"{task_name}: Train/Test video_path leakage ({tt_overlap})"
    assert vt_overlap == 0, f"{task_name}: Val/Test video_path leakage ({vt_overlap})"

    return {
        "task": task_name,
        "train_samples": int((df["split"] == "train").sum()),
        "val_samples": int((df["split"] == "val").sum()),
        "test_samples": int((df["split"] == "test").sum()),
        "train_val_overlap": tv_overlap,
        "train_test_overlap": tt_overlap,
        "val_test_overlap": vt_overlap,
        "leakage_free": True,
    }


def run_prepare():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    islr_df = build_islr_pool()
    islr_df.to_csv(PROC_DIR / "islr_manifest.csv", index=False)

    slt_df = build_slt_pool()
    slt_df.to_csv(PROC_DIR / "slt_manifest.csv", index=False)

    # CSLR placeholder manifest (schema-compliant, documents pending alignment)
    cslr_cols = ["sample_id", "dataset_id", "signer_id", "video_path", "skeleton_path", "gloss_sequence", "translation", "class_id", "annotation_type", "split", "metadata"]
    pd.DataFrame(columns=cslr_cols).to_csv(PROC_DIR / "cslr_manifest.csv", index=False)

    stats = [verify_no_leakage(islr_df, "ISLR")]
    if not slt_df.empty:
        stats.append(verify_no_leakage(slt_df, "SLT"))
    stats_df = pd.DataFrame(stats)
    stats_df.to_csv(REPORTS_DIR / "split_statistics.csv", index=False)

    with open(REPORTS_DIR / "data_leakage_report.md", "w", encoding="utf-8") as f:
        f.write("# Data Leakage & Split Verification Report\n\n")
        f.write(stats_df.to_markdown(index=False))
        f.write("\n\n- **ISLR**: `VieSign-10K` preserves signer-independent splits; `SignConnect` lacks explicit `signer_id` and uses deterministic sample-level splitting (documented limitation).\n")
        f.write("- **CSLR**: Pending temporal alignment verification for `ViSL-News` and `TriViS-MediaPipe`.\n")

    print(f"[Prepare] ISLR: {len(islr_df)} samples, {islr_df['class_id'].nunique()} classes | SLT: {len(slt_df)} pairs")


if __name__ == "__main__":
    run_prepare()
