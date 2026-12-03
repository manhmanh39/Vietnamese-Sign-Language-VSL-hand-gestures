#!/usr/bin/env python3
"""Extract local MediaPipe Holistic keypoints for Text-to-Sign video entries."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.scripts.extract_skeleton_viesign10k_mediapipe import extract_one_video


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "processed" / "text_to_sign_manifest.csv"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "processed" / "text_to_sign_skeletons"
DEFAULT_OUTPUT_MANIFEST = ROOT / "data" / "processed" / "text_to_sign_skeleton_manifest.csv"


def _has_visible_landmarks(keypoints: np.ndarray) -> bool:
    if keypoints.ndim != 3 or keypoints.shape[1:] != (75, 3) or not len(keypoints):
        return False
    finite = np.isfinite(keypoints[:, :, :2]).all(axis=2)
    body = finite[:, :33] & (keypoints[:, :33, 2] > 0.1)
    hand = finite[:, 33:] & np.any(np.abs(keypoints[:, 33:, :2]) > 1e-6, axis=2)
    return bool(np.any(body) or np.any(hand))


def _output_path(sample_id: str, output_dir: Path) -> Path:
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:20]
    return output_dir / f"{digest}.npz"


def _relative_path(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _extract_record(task: tuple[dict, Path, int]) -> dict:
    row, output_dir, frame_step = task
    sample_id = str(row["sample_id"]).strip()
    video_path = ROOT / str(row["video_path"]).strip()
    output_path = _output_path(sample_id, output_dir)

    if not video_path.is_file():
        return {"sample_id": sample_id, "error": f"video missing: {video_path}"}

    if output_path.is_file():
        try:
            with np.load(output_path) as saved:
                keypoints = np.asarray(saved["keypoints"], dtype=np.float32)
            if _has_visible_landmarks(keypoints):
                return _record(row, output_path, keypoints, "reused")
        except Exception:
            pass

    try:
        keypoints = extract_one_video(video_path, frame_step=frame_step)
        if not _has_visible_landmarks(keypoints):
            return {"sample_id": sample_id, "error": "no visible pose or hand landmarks"}

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_name(f"{output_path.stem}.tmp.npz")
        try:
            np.savez_compressed(temporary_path, keypoints=keypoints)
            temporary_path.replace(output_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return _record(row, output_path, keypoints, "extracted")
    except Exception as error:
        return {"sample_id": sample_id, "error": str(error)}


def _record(row: dict, output_path: Path, keypoints: np.ndarray, status: str) -> dict:
    return {
        "sample_id": str(row["sample_id"]).strip(),
        "skeleton_path": _relative_path(output_path),
        "source": str(row.get("source", "")),
        "gloss": str(row.get("gloss", "")),
        "frame_count": len(keypoints),
        "pose_frames": int(np.any(keypoints[:, :33, 2] > 0.1, axis=1).sum()),
        "left_hand_frames": int(np.any(np.abs(keypoints[:, 33:54, :2]) > 1e-6, axis=(1, 2)).sum()),
        "right_hand_frames": int(np.any(np.abs(keypoints[:, 54:75, :2]) > 1e-6, axis=(1, 2)).sum()),
        "status": status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-manifest", type=Path, default=DEFAULT_OUTPUT_MANIFEST)
    parser.add_argument("--source", default="SignConnect")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--frame-step", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.workers < 1 or args.frame_step < 1 or args.limit < 0:
        parser.error("workers and frame-step must be positive; limit cannot be negative")

    input_path = args.input if args.input.is_absolute() else ROOT / args.input
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_manifest = (
        args.output_manifest
        if args.output_manifest.is_absolute()
        else ROOT / args.output_manifest
    )
    frame = pd.read_csv(input_path, dtype=str).fillna("")
    required = {"sample_id", "video_path", "gloss", "source"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Input manifest lacks columns: {sorted(missing_columns)}")

    frame = frame[frame["source"].eq(args.source)].copy()
    if args.limit:
        frame = frame.head(args.limit)
    if frame["sample_id"].duplicated().any():
        raise ValueError("Input manifest contains duplicate sample_id values.")

    tasks = [
        (row, output_dir, args.frame_step)
        for row in frame.to_dict("records")
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    failures = []
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(_extract_record, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            completed += 1
            if "error" in result:
                failures.append(result)
                print(f"[FAIL] {result['sample_id']}: {result['error']}", flush=True)
            else:
                results.append(result)
            if completed % 50 == 0 or completed == len(tasks):
                print(
                    f"[PROGRESS] {completed}/{len(tasks)} complete; "
                    f"{len(results)} usable; {len(failures)} failed",
                    flush=True,
                )

    results.sort(key=lambda result: result["sample_id"])
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = output_manifest.with_name(f"{output_manifest.name}.tmp")
    pd.DataFrame(results).to_csv(temporary_manifest, index=False)
    temporary_manifest.replace(output_manifest)
    print(f"[DONE] usable={len(results)} failed={len(failures)}", flush=True)
    print(f"[OUTPUT] {output_manifest}", flush=True)


if __name__ == "__main__":
    main()