#!/usr/bin/env python3
"""Measure local webcam endpoint latency using replayed real video frames."""

import argparse
import base64
import json
import math
import time
import uuid
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/processed/islr_manifest.csv"
OUT = ROOT / "research_reports/webcam_e2e_stream_replay_2026-12-02.json"


def request_json(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="GET" if data is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def load_video_frames(path, count):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count < 1:
        capture.release()
        raise ValueError(f"Video has no frames: {path}")
    indices = np.linspace(0, frame_count - 1, count).round().astype(int)
    frames = []
    decode_started = time.perf_counter()
    current_index = 0
    requested = set(indices.tolist())
    while len(frames) < count:
        ok, frame = capture.read()
        if not ok:
            break
        if current_index in requested:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(rgb)
        current_index += 1
    capture.release()
    decode_ms = (time.perf_counter() - decode_started) * 1000.0
    if not frames:
        raise ValueError(f"Expected {count} decoded frames, got {len(frames)}.")
    while len(frames) < count:
        frames.append(frames[-1])
    return frames, decode_ms


def load_video_capture_frames(path, capture_fps):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if frame_count < 1:
        capture.release()
        raise ValueError(f"Video has no frames: {path}")
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 30.0
    stride = max(1, round(source_fps / capture_fps))
    effective_fps = source_fps / stride
    frames = []
    decode_started = time.perf_counter()
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % stride == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_index += 1
    capture.release()
    decode_ms = (time.perf_counter() - decode_started) * 1000.0
    if not frames:
        raise ValueError("Video contains no frames at the requested replay FPS.")
    return frames, decode_ms, source_fps, effective_fps


def replay_frame_window(frames, window_size, latest_frame_index):
    if not frames or window_size < 1 or latest_frame_index + 1 < window_size:
        raise ValueError("A full replay window is not yet available.")
    start_index = latest_frame_index - window_size + 1
    window = [frames[index % len(frames)] for index in range(start_index, latest_frame_index + 1)]
    return window, start_index, latest_frame_index


def dropped_replay_frame_count(previous_window_end, current_window_start):
    if previous_window_end is None:
        return 0
    return max(0, current_window_start - previous_window_end - 1)


def advance_inference_deadline(next_deadline, completed_at, interval):
    dropped_ticks = 0
    while next_deadline <= completed_at:
        next_deadline += interval
        dropped_ticks += 1
    return next_deadline, dropped_ticks


def encode_frames(frames):
    encoded = []
    started = time.perf_counter()
    for frame in frames:
        ok, jpeg = cv2.imencode(
            ".jpg",
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        if not ok:
            raise RuntimeError("JPEG encoding failed.")
        encoded.append(
            "data:image/jpeg;base64,"
            + base64.b64encode(jpeg.tobytes()).decode("ascii")
        )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return encoded, elapsed_ms


def percentile(values, percentile_value):
    return round(float(np.percentile(values, percentile_value)), 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/v1")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--frames-per-request", type=int, default=32)
    parser.add_argument("--capture-fps", type=float, default=10.0)
    parser.add_argument("--inference-fps", type=float, default=5.0)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument(
        "--model",
        choices=("rgb", "pose", "spatial_dg", "late_fusion", "fusion"),
        default="rgb",
    )
    args = parser.parse_args()
    if (
        args.samples < 1
        or args.warmup < 0
        or args.frames_per_request < 1
        or not np.isfinite(args.capture_fps)
        or args.capture_fps <= 0
        or not np.isfinite(args.inference_fps)
        or args.inference_fps <= 0
    ):
        raise ValueError(
            "samples, frame count, and replay FPS values must be positive; "
            "warmup must be non-negative."
        )

    health = request_json(f"{args.url.rstrip('/')}/health")
    if health.get("status") != "ok":
        raise RuntimeError(f"API health check failed: {health}")
    video_path = args.video
    expected_gloss = None
    manifest = pd.read_csv(MANIFEST)
    validation = manifest.loc[
        manifest["dataset_id"].eq("VieSign-10K")
        & manifest["split"].eq("val")
    ]
    if video_path is None:
        candidates = validation
        if candidates.empty:
            raise ValueError("No compatible VieSign training video in ISLR manifest.")
        selected = candidates.iloc[0]
        video_path = ROOT / str(selected["video_path"])
        expected_gloss = str(selected["gloss_sequence"])
    else:
        resolved_video = video_path.resolve()
        for row in validation.itertuples():
            candidate_path = (ROOT / str(row.video_path)).resolve()
            if candidate_path == resolved_video:
                expected_gloss = str(row.gloss_sequence)
                break

    if args.stream:
        frames, decode_ms, source_video_fps, replay_capture_fps = (
            load_video_capture_frames(video_path, args.capture_fps)
        )
    else:
        frames, decode_ms = load_video_frames(video_path, args.frames_per_request)
        source_video_fps = None
        replay_capture_fps = None
    endpoint = "webcam/stream" if args.stream else "webcam/predict-frames"
    session_id = uuid.uuid4().hex if args.stream else None
    replay_index = 0
    encoding_ms = []
    request_payload_bytes = []
    stream_started = time.perf_counter()
    prefill_seconds = (
        args.frames_per_request / replay_capture_fps
        if args.stream
        else 0.0
    )
    inference_interval = 1.0 / args.inference_fps
    first_inference_delay = (
        math.ceil(prefill_seconds / inference_interval - 1e-9)
        * inference_interval
        if args.stream
        else 0.0
    )
    next_request_deadline = stream_started + first_inference_delay
    previous_window_end = None
    dropped_inference_ticks = 0
    dropped_replay_frames = 0

    def replay_request():
        nonlocal replay_index
        nonlocal next_request_deadline
        nonlocal previous_window_end
        nonlocal dropped_inference_ticks
        nonlocal dropped_replay_frames
        if args.stream:
            wait_seconds = next_request_deadline - time.perf_counter()
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            now = time.perf_counter()
            captured_frames = int(
                (now - stream_started) * replay_capture_fps + 1e-6
            )
            latest_frame_index = max(
                args.frames_per_request - 1,
                captured_frames - 1,
            )
            window, window_start, window_end = replay_frame_window(
                frames, args.frames_per_request, latest_frame_index
            )
            dropped_replay_frames += dropped_replay_frame_count(
                previous_window_end, window_start
            )
            previous_window_end = window_end
        else:
            window = frames[:args.frames_per_request]
            window_start = 0
            window_end = args.frames_per_request - 1
        encoded_frames, encode_ms = encode_frames(window)
        encoding_ms.append(encode_ms)
        payload = {"frames": encoded_frames, "model": args.model}
        if session_id is not None:
            payload["session_id"] = session_id
        request_payload_bytes.append(len(json.dumps(payload).encode("utf-8")))
        replay_index += 1
        request_started = time.perf_counter()
        response = request_json(
            f"{args.url.rstrip('/')}/{endpoint}",
            payload,
        )
        roundtrip_ms = (time.perf_counter() - request_started) * 1000.0
        if args.stream:
            next_request_deadline, missed = advance_inference_deadline(
                next_request_deadline + inference_interval,
                time.perf_counter(),
                inference_interval,
            )
            dropped_inference_ticks += missed
        return response, encode_ms, roundtrip_ms, window_start, window_end

    warmup_metrics = []
    for _ in range(args.warmup):
        response, _, warmup_roundtrip_ms, _, _ = replay_request()
        if response.get("status") not in ("recognized", "uncertain"):
            raise RuntimeError(f"Webcam endpoint rejected replay frames: {response}")
        warmup_metrics.append(
            {
                "client_to_response_ms": round(warmup_roundtrip_ms, 3),
                "server_total_ms": float(response["latency_ms"]),
                "server_preprocessing_ms": float(response["preprocessing_latency_ms"]),
                "model_inference_ms": float(response["model_inference_latency_ms"]),
                "pose_extraction_ms": float(
                    response.get("pose_extraction_latency_ms", 0.0)
                ),
                "pose_frames_processed": int(
                    response.get("pose_frames_processed", 0)
                ),
            }
        )

    roundtrip_ms = []
    server_latency_ms = []
    preprocessing_latency_ms = []
    model_inference_latency_ms = []
    pose_extraction_latency_ms = []
    pose_frames_processed = []
    model_used = set()
    raw_predictions = []
    stable_predictions = []
    emitted_predictions = []
    dropped_ticks_before_measurement = dropped_inference_ticks
    dropped_frames_before_measurement = dropped_replay_frames
    measurement_started = time.perf_counter()
    for _ in range(args.samples):
        response, encode_elapsed_ms, request_elapsed_ms, _, _ = replay_request()
        roundtrip_ms.append(request_elapsed_ms)
        if response.get("status") not in ("recognized", "uncertain"):
            raise RuntimeError(f"Webcam endpoint returned an error: {response}")
        server_latency_ms.append(float(response["latency_ms"]))
        preprocessing_latency_ms.append(float(response["preprocessing_latency_ms"]))
        model_inference_latency_ms.append(float(response["model_inference_latency_ms"]))
        pose_extraction_latency_ms.append(
            float(response.get("pose_extraction_latency_ms", 0.0))
        )
        pose_frames_processed.append(int(response.get("pose_frames_processed", 0)))
        model_used.add(str(response.get("model_used", "unknown")))
        raw_predictions.append(response.get("raw_gloss"))
        stable_predictions.append(response.get("stable_gloss"))
        if response.get("emitted_gloss"):
            emitted_predictions.append(response["emitted_gloss"])
    measurement_elapsed_seconds = time.perf_counter() - measurement_started

    non_abstained = [gloss for gloss in raw_predictions if gloss]
    dominant_raw_fraction = (
        max(non_abstained.count(gloss) for gloss in set(non_abstained))
        / len(non_abstained)
        if non_abstained
        else 0.0
    )
    stable_outputs = [gloss for gloss in stable_predictions if gloss]
    stream_session_reset = False
    if session_id is not None:
        reset_response = request_json(
            f"{args.url.rstrip('/')}/webcam/stream/reset",
            {"session_id": session_id},
        )
        if reset_response.get("status") != "ok":
            raise RuntimeError(f"Could not reset replay session: {reset_response}")
        stream_session_reset = True
    stability_report = None
    if args.stream:
        stability_report = {
            "stable_output_coverage": round(len(stable_outputs) / args.samples, 4),
            "dominant_raw_prediction_fraction": round(dominant_raw_fraction, 4),
            "distinct_raw_predictions": len(set(non_abstained)),
            "emitted_gloss_count": len(emitted_predictions),
            "emitted_glosses": emitted_predictions,
            "raw_top1_accuracy": (
                round(
                    sum(gloss == expected_gloss for gloss in raw_predictions)
                    / args.samples,
                    4,
                )
                if expected_gloss is not None
                else None
            ),
            "stable_prediction_accuracy": (
                round(
                    sum(gloss == expected_gloss for gloss in stable_predictions if gloss)
                    / len(stable_outputs),
                    4,
                )
                if expected_gloss is not None and stable_outputs
                else None
            ),
        }

    result = {
        "benchmark": "recorded-video webcam endpoint replay; not live-camera latency",
        "video": str(video_path.relative_to(ROOT) if video_path.is_relative_to(ROOT) else video_path),
        "requested_model": args.model,
        "endpoint": endpoint,
        "stream_smoothing_enabled": args.stream,
        "stream_session_reset_after_benchmark": stream_session_reset,
        "model_used": sorted(model_used),
        "expected_gloss_from_validation_manifest": expected_gloss,
        "requests": args.samples,
        "warmup_requests": args.warmup,
        "first_warmup_request_cold_start": (
            warmup_metrics[0] if warmup_metrics else None
        ),
        "steady_state_latency_excludes_warmup_requests": True,
        "frames_per_request": args.frames_per_request,
        "replay_window_step_frames": (
            round(replay_capture_fps / args.inference_fps, 3)
            if args.stream
            else 0
        ),
        "recorded_video_source_fps": source_video_fps,
        "replay_capture_fps": replay_capture_fps,
        "requested_inference_fps": args.inference_fps if args.stream else None,
        "replay_initial_window_fill_ms": round(prefill_seconds * 1000.0, 3),
        "first_request_after_stream_start_ms": (
            round(first_inference_delay * 1000.0, 3) if args.stream else None
        ),
        "request_payload_bytes": {
            "median": int(np.median(request_payload_bytes)),
            "max": int(np.max(request_payload_bytes)),
        },
        "jpeg_quality": 90,
        "offline_video_decode_ms": round(decode_ms, 3),
        "client_jpeg_base64_encode_ms": {
            "p50": percentile(encoding_ms, 50),
            "p95": percentile(encoding_ms, 95),
        },
        "client_to_response_roundtrip_ms": {
            "p50": percentile(roundtrip_ms, 50),
            "p95": percentile(roundtrip_ms, 95),
            "mean": round(float(np.mean(roundtrip_ms)), 3),
            "max": round(float(np.max(roundtrip_ms)), 3),
        },
        "server_reported_inference_and_preprocess_ms": {
            "p50": percentile(server_latency_ms, 50),
            "p95": percentile(server_latency_ms, 95),
            "mean": round(float(np.mean(server_latency_ms)), 3),
        },
        "server_preprocessing_ms": {
            "p50": percentile(preprocessing_latency_ms, 50),
            "p95": percentile(preprocessing_latency_ms, 95),
        },
        "model_inference_ms": {
            "p50": percentile(model_inference_latency_ms, 50),
            "p95": percentile(model_inference_latency_ms, 95),
        },
        "pose_extraction_ms": {
            "p50": percentile(pose_extraction_latency_ms, 50),
            "p95": percentile(pose_extraction_latency_ms, 95),
        },
        "pose_frames_processed_per_request": {
            "p50": percentile(pose_frames_processed, 50),
            "p95": percentile(pose_frames_processed, 95),
            "total": int(sum(pose_frames_processed)),
        },
        "prediction_stability": stability_report,
        "throughput_requests_per_second": round(
            args.samples / measurement_elapsed_seconds, 3
        ) if measurement_elapsed_seconds > 0 else 0.0,
        "measured_replay_elapsed_seconds": round(measurement_elapsed_seconds, 3),
        "dropped_inference_ticks_during_measurement": (
            dropped_inference_ticks - dropped_ticks_before_measurement
            if args.stream
            else None
        ),
        "dropped_replay_frames_during_measurement": (
            dropped_replay_frames - dropped_frames_before_measurement
            if args.stream
            else None
        ),
        "recorded_video_looped_during_replay": (
            previous_window_end is not None
            and previous_window_end >= len(frames)
            if args.stream
            else False
        ),
        "throughput_scope": (
            "Successful API inferences per paced replay second; camera capture is simulated."
            if args.stream
            else "Request plus client JPEG/base64 encoding; no capture pacing."
        ),
        "peak_vram_mb": request_json(f"{args.url.rstrip('/')}/health").get(
            "gpu_peak_memory_allocated_mb"
        ),
        "camera_capture_included": False,
        "interpretation": (
            "Client request-to-response includes JSON transfer, server base64/JPEG decode, "
            "frame resizing, model inference, and response transfer. It is not live "
            "camera-to-text latency; the local machine has no /dev/video device."
        ),
    }
    output_path = args.output
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    result["report_path"] = (
        str(output_path.relative_to(ROOT))
        if output_path.is_relative_to(ROOT)
        else str(output_path)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
