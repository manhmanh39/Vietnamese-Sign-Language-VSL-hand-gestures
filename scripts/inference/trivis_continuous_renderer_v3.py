#!/usr/bin/env python3
"""Render planned gloss segments into one continuous TriViS pose MP4."""

import json
import glob
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "VSL_Dataset/TriViS-MediaPipe/data"
OUT = ROOT / "research_outputs/text_to_sign"


def find_row(pose_key):
    for shard in sorted(glob.glob(str(DATA / "*.parquet"))):
        table = pq.read_table(shard, columns=["pose_pts", "pose_conf", "left_hand_pts", "left_hand_conf", "right_hand_pts", "right_hand_conf", "key"])
        frame = table.to_pandas()
        match = frame[frame["key"] == pose_key]
        if not match.empty:
            return match.iloc[0].to_dict()
    return None


def frame_array(values):
    frames = []
    for frame in values:
        points = []
        for point in frame:
            arr = np.asarray(point, dtype=np.float32).reshape(-1)
            points.append(arr[:3])
        frames.append(np.asarray(points, dtype=np.float32).reshape(-1, 3))
    return np.asarray(frames, dtype=np.float32)


def resample(values, target_frames):
    if values is None:
        return None
    arr = frame_array(values)
    if arr.shape[0] == 0:
        return np.zeros((target_frames, arr.shape[-2] if arr.ndim > 2 else 33, 3), dtype=np.float32)
    indices = np.linspace(0, arr.shape[0] - 1, target_frames)
    low = np.floor(indices).astype(int)
    high = np.ceil(indices).astype(int)
    alpha = (indices - low)[:, None, None]
    return arr[low] * (1 - alpha) + arr[high] * alpha


def draw(image, pose, left, right, label):
    h, w = image.shape[:2]
    def project(points):
        arr = np.asarray(points, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 3)
        return [(int(p[0] * w), int(p[1] * h)) for p in arr]

    pose_xy = project(pose)
    left_xy = project(left)
    right_xy = project(right)
    for point in pose_xy:
        cv2.circle(image, point, 3, (235, 238, 240), -1, cv2.LINE_AA)
    edges = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(0,11),(0,12)]
    for a,b in edges:
        cv2.line(image, pose_xy[a], pose_xy[b], (70, 170, 170), 2, cv2.LINE_AA)
    for hand_xy in (left_xy, right_xy):
        if not hand_xy:
            continue
        cv2.circle(image, hand_xy[0], 4, (210,140,70), -1, cv2.LINE_AA)
        for finger in ((0,1,2,3,4),(0,5,6,7,8),(0,9,10,11,12),(0,13,14,15,16),(0,17,18,19,20)):
            for a,b in zip(finger[:-1], finger[1:]):
                cv2.line(image, hand_xy[a], hand_xy[b], (210,140,70), 2, cv2.LINE_AA)
    cv2.rectangle(image, (12, 430), (628, 466), (28,28,28), -1)
    cv2.putText(image, label[:55], (22,452), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235,235,235), 1, cv2.LINE_AA)
    return image


def render_plan(plan, output_name="continuous_v3.mp4", segment_frames=24, crossfade_frames=6):
    OUT.mkdir(parents=True, exist_ok=True)
    if not plan.get("supported"):
        raise ValueError("Unsupported gloss sequence")

    segments = []
    for segment in plan["segments"]:
        row = find_row(segment["pose_key"])
        if row is None:
            raise ValueError(f"Missing pose source: {segment['pose_key']}")
        pose = resample(row["pose_pts"], segment_frames)
        left = resample(row["left_hand_pts"], segment_frames)
        right = resample(row["right_hand_pts"], segment_frames)
        segments.append({"gloss": segment["gloss"], "pose": pose, "left": left, "right": right, "source": segment})

    writer = cv2.VideoWriter(str(OUT / output_name), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640,480))
    provenance = []
    all_frames = []
    for segment_index, segment in enumerate(segments):
        for frame_index in range(segment_frames):
            alpha = 1.0
            next_segment = segments[segment_index + 1] if segment_index + 1 < len(segments) else None
            if next_segment is not None and frame_index >= segment_frames - crossfade_frames:
                blend = (frame_index - (segment_frames - crossfade_frames) + 1) / crossfade_frames
                blend = min(1.0, max(0.0, blend))
                next_frame_index = int(round(blend * (next_segment["pose"].shape[0] - 1)))
                pose = segment["pose"][frame_index] * (1-blend) + next_segment["pose"][next_frame_index] * blend
                left = segment["left"][frame_index] * (1-blend) + next_segment["left"][next_frame_index] * blend
                right = segment["right"][frame_index] * (1-blend) + next_segment["right"][next_frame_index] * blend
            else:
                pose = segment["pose"][frame_index]
                left = segment["left"][frame_index]
                right = segment["right"][frame_index]
            image = np.full((480,640,3),18,dtype=np.uint8)
            draw(image,pose,left,right,f"{segment['gloss']} | retrieved: {segment['source']['pose_key'].split('/')[-1]}")
            writer.write(image)
            all_frames.append(image)
            if segment_index not in provenance:
                provenance.append(segment_index)
    writer.release()
    return OUT / output_name, len(all_frames), provenance


def main():
    plan = {"supported": True, "segments": [
        {"gloss":"tôi","pose_key":"train/Group1/Buoi_1/Front/0002_group1_00002_front_lab_001.mp4","view":"front","group":"group1","scene":"lab","fps":30.0,"duration_frames":192,"source_transcript":"Tôi thích mùa mưa nhất.","source_shard":"shard_00000-train.parquet"},
        {"gloss":"lớp","pose_key":"train/Group1/Buoi_1/Front/0049_group1_00049_front_lab_003.mp4","view":"front","group":"group1","scene":"lab","fps":30.0,"duration_frames":134,"source_transcript":"Bạn học lớp mấy?","source_shard":"shard_00000-train.parquet"},
        {"gloss":"12","pose_key":"train/Group1/Buoi_1/Front/0101_group1_00101_front_lab_006.mp4","view":"front","group":"group1","scene":"lab","fps":30.0,"duration_frames":137,"source_transcript":"Tôi học lớp 12.","source_shard":"shard_00000-train.parquet"},
        {"gloss":"học","pose_key":"train/Group1/Buoi_1/Front/0048_group1_00048_front_lab_003.mp4","view":"front","group":"group1","scene":"lab","fps":30.0,"duration_frames":156,"source_transcript":"Bạn học mấy môn?","source_shard":"shard_00000-train.parquet"},
    ]}
    try:
        output,frames,provenance=render_plan(plan)
        print(json.dumps({"status":"ok","video":str(output.relative_to(ROOT)),"frames":frames,"duration_sec":round(frames/30.0,3),"size":output.stat().st_size,"provenance_segments":len(provenance)},ensure_ascii=False,indent=2))
    except Exception as exc:
        print(json.dumps({"status":"error","message":str(exc)},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
