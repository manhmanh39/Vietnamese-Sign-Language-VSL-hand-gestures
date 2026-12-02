#!/usr/bin/env python3
"""
Extract full MediaPipe‑Holistic (pose + hands) landmarks from VieSign‑10K videos.

Outputs:
    data/processed/skeleton_viesign10k/
        └─ <video_id>.npz          # keypoints array (T, 75, 3) – x,y,visibility
    data/processed/skeleton_viesign10k_manifest.csv
        # Mirrors the original ISLR manifest but points to the skeleton files.
"""

import argparse
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import mediapipe as mp
import sys

# ---------------------------------------------------------------------------
# Paths (project root is three levels up from this file)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]  # /home/embiekhochiu/manh_code/VSL
MANIFEST_IN = ROOT / "data" / "processed" / "islr_manifest.csv"
OUT_DIR = ROOT / "data" / "processed" / "skeleton_viesign10k"

# ---------------------------------------------------------------------------
# MediaPipe setup – Holistic gives 33 pose + 21 left‑hand + 21 right‑hand = 75
# ---------------------------------------------------------------------------
mp_holistic = mp.solutions.holistic


def create_holistic_tracker():
    return mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=2,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def extract_one_video(video_path: Path, frame_step: int = 5):
    """Return a (T,75,3) array of normalized landmarks.
    Missing detections are zeroed. Pose visibility uses MediaPipe confidence;
    detected hand landmarks are marked visible because their visibility field is
    not a reliable per-landmark confidence.
    """
    if frame_step < 1:
        raise ValueError("frame_step must be at least 1.")
    cap = cv2.VideoCapture(str(video_path))
    seq = []
    idx = 0
    tracker = None
    try:
        tracker = create_holistic_tracker()
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if idx % frame_step != 0:
                idx += 1
                continue
            # MediaPipe expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = tracker.process(rgb)
            # Prepare empty landmark array
            kp = np.zeros((75, 3), dtype=np.float32)
            # Pose: first 33 landmarks
            if results.pose_landmarks:
                for i, lm in enumerate(results.pose_landmarks.landmark):
                    if i >= 33:
                        break
                    kp[i, 0] = lm.x
                    kp[i, 1] = lm.y
                    kp[i, 2] = getattr(lm, "visibility", 1.0)
            # Left hand: indices 33‑53
            if results.left_hand_landmarks:
                for i, lm in enumerate(results.left_hand_landmarks.landmark):
                    kp[33 + i, 0] = lm.x
                    kp[33 + i, 1] = lm.y
                    kp[33 + i, 2] = 1.0
            # Right hand: indices 54‑74
            if results.right_hand_landmarks:
                for i, lm in enumerate(results.right_hand_landmarks.landmark):
                    kp[54 + i, 0] = lm.x
                    kp[54 + i, 1] = lm.y
                    kp[54 + i, 2] = 1.0
            seq.append(kp)
            idx += 1
    finally:
        cap.release()
        if tracker is not None:
            tracker.close()
    if not seq:
        return np.empty((0, 75, 3), dtype=np.float32)
    return np.stack(seq)


def main(
    pilot: int = 0,
    frame_step: int = 5,
    manifest_in: Path = MANIFEST_IN,
    out_dir: Path = OUT_DIR,
    splits: list[str] | None = None,
):
    manifest_in = Path(manifest_in)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = out_dir / "skeleton_viesign10k_manifest.csv"
    df = pd.read_csv(manifest_in)
    df = df[["sample_id", "split", "class_id", "video_path"]]
    if splits:
        df = df[df["split"].isin(splits)].reset_index(drop=True)
    records = []
    failures = 0
    processed = 0
    iterator = df.iterrows()
    if pilot > 0:
        iterator = iter(list(df.iterrows())[:pilot])
    for _, row in iterator:
        video_rel = row["video_path"]
        video_path = ROOT / video_rel
        video_id = Path(video_rel).stem
        out_npz = out_dir / f"{video_id}.npz"
        skeleton_path = (
            str(out_npz.relative_to(ROOT))
            if out_npz.is_relative_to(ROOT)
            else str(out_npz)
        )
        if out_npz.exists():
            records.append({
                "sample_id": row["sample_id"],
                "skeleton_path": skeleton_path,
                "split": row["split"],
                "class_id": row["class_id"],
            })
            continue
        try:
            keypoints = extract_one_video(video_path, frame_step=frame_step)
            np.savez_compressed(out_npz, keypoints=keypoints)
            records.append({
                "sample_id": row["sample_id"],
                "skeleton_path": skeleton_path,
                "split": row["split"],
                "class_id": row["class_id"],
            })
            processed += 1
        except Exception as e:
            failures += 1
            print(f"[WARN] Failed on {video_path}: {e}", file=sys.stderr)
        if (processed + failures) % 100 == 0:
            print(f"[INFO] Processed {processed} videos, {failures} failures")
    manifest_df = pd.DataFrame(records)
    manifest_df.to_csv(manifest_out, index=False)
    total = len(df)
    print("\n=== Extraction summary ===")
    print(f"Total videos in ISLR manifest      : {total}")
    print(f"Videos already present (skipped)   : {total - processed - failures}")
    print(f"Videos newly processed             : {processed}")
    print(f"Failed extractions                 : {failures}")
    print(f"Output directory                    : {out_dir}")
    print(f"Output manifest                     : {manifest_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract MediaPipe‑Holistic keypoints from VieSign‑10K")
    parser.add_argument("--pilot", type=int, default=0, help="process only first N videos (0 = full)")
    parser.add_argument("--frame_step", type=int, default=5, help="subsample frames")
    parser.add_argument("--manifest-in", type=Path, default=MANIFEST_IN)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"))
    args = parser.parse_args()
    main(
        pilot=args.pilot,
        frame_step=args.frame_step,
        manifest_in=args.manifest_in,
        out_dir=args.out_dir,
        splits=args.splits,
    )
