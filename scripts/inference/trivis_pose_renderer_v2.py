#!/usr/bin/env python3
"""Render conservative TriViS pose retrieval as an ordered body/hand avatar MP4."""

import glob
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "VSL_Dataset/TriViS-MediaPipe/data"
OUT = ROOT / "research_outputs/text_to_sign"


def find_pose_row(pose_key):
    for shard in sorted(glob.glob(str(DATA / "*.parquet"))):
        table = pq.read_table(shard, columns=["pose_pts", "pose_conf", "face_pts", "face_conf", "left_hand_pts", "left_hand_conf", "right_hand_pts", "right_hand_conf", "key"])
        frame = table.to_pandas()
        match = frame[frame["key"] == pose_key]
        if not match.empty:
            return match.iloc[0].to_dict()
    return None


def resample(points, target_frames=32):
    frames = len(points)
    if frames <= 0:
        return np.zeros((target_frames, 33, 3), dtype=np.float32)
    source_indices = np.linspace(0, frames - 1, target_frames)
    source = np.asarray(points, dtype=object)
    source_array = np.stack([
        np.asarray([
            np.asarray(point, dtype=np.float32).reshape(-1)[:3]
            for point in frame
        ], dtype=np.float32).reshape(-1, 3)
        for frame in source
    ])
    indices_low = np.floor(source_indices).astype(int)
    indices_high = np.ceil(source_indices).astype(int)
    alpha = (source_indices - indices_low)[:, None, None]
    return source_array[indices_low] * (1.0 - alpha) + source_array[indices_high] * alpha


def draw_pose_frame(image, pose, left_hand, right_hand):
    h, w = image.shape[:2]
    def project(points):
        points = np.asarray(points, dtype=np.float32)
        if points.ndim == 1:
            points = points.reshape(-1, 3)
        return [(int(p[0] * w), int(p[1] * h)) for p in points]

    pose_xy = project(pose)
    left_xy = project(left_hand)
    right_xy = project(right_hand)
    for point in pose_xy:
        cv2.circle(image, point, 3, (236, 238, 240), -1, cv2.LINE_AA)
    edges = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (0, 11), (0, 12)]
    for a, b in edges:
        if a < len(pose_xy) and b < len(pose_xy):
            cv2.line(image, pose_xy[a], pose_xy[b], (80, 170, 170), 2, cv2.LINE_AA)
    for hand_xy in (left_xy, right_xy):
        if hand_xy:
            wrist = hand_xy[0]
            cv2.circle(image, wrist, 4, (210, 140, 70), -1, cv2.LINE_AA)
            for finger in ((0,1,2,3,4), (0,5,6,7,8), (0,9,10,11,12), (0,13,14,15,16), (0,17,18,19,20)):
                for a, b in zip(finger[:-1], finger[1:]):
                    cv2.line(image, hand_xy[a], hand_xy[b], (210, 140, 70), 2, cv2.LINE_AA)
    return image


def render_pose_sequence(pose_keys, fps=30.0, target_frames=32, output_name="trivis_pose_sequence.mp4"):
    OUT.mkdir(parents=True, exist_ok=True)
    sequence_pose = []
    sequence_left = []
    sequence_right = []
    for pose_key in pose_keys:
        row = find_pose_row(pose_key)
        if row is None:
            raise ValueError(f"Pose source missing: {pose_key}")
        pose = resample(row["pose_pts"], target_frames)
        left = resample(row["left_hand_pts"] if row["left_hand_pts"] is not None else np.zeros((0, 21, 3), dtype=np.float32), target_frames)
        right = resample(row["right_hand_pts"] if row["right_hand_pts"] is not None else np.zeros((0, 21, 3), dtype=np.float32), target_frames)
        sequence_pose.append(pose)
        sequence_left.append(left)
        sequence_right.append(right)

    pose_all = np.concatenate(sequence_pose, axis=0)
    left_all = np.concatenate(sequence_left, axis=0)
    right_all = np.concatenate(sequence_right, axis=0)
    if len(pose_all) > target_frames:
        pose_all = np.concatenate([pose_all[i:i+target_frames] for i in range(0, len(pose_all), target_frames)], axis=0)

    width, height = 640, 480
    output = OUT / output_name
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for pose, left, right in zip(pose_all, left_all, right_all):
        image = np.full((height, width, 3), 18, dtype=np.uint8)
        cv2.putText(image, "TriViS pose retrieval", (24, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1, cv2.LINE_AA)
        draw_pose_frame(image, pose, left, right)
        writer.write(image)
    writer.release()
    return output


def main():
    key = "train/Group1/Buoi_1/Front/0101_group1_00101_front_lab_006.mp4"
    try:
        output = render_pose_sequence([key], fps=30.0, target_frames=32, output_name="t2s_supportive.mp4")
        print(json.dumps({"status": "ok", "video": str(output.relative_to(ROOT)), "size": output.stat().st_size, "pose_keys": [key]}, ensure_ascii=False, indent=2))
    except Exception as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
