#!/usr/bin/env python3
"""Compare webcam API models on the validation split using recorded clips."""

import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "processed" / "islr_manifest.csv"
RGB_CHECKPOINT_PATH = ROOT / "checkpoints_combined_resnet50" / "sign_model_best.pt"
DEFAULT_OUTPUT = ROOT / "research_reports" / "webcam_model_comparison_validation.json"
MODEL_OUTPUT_NAMES = {
    "rgb": "rgb",
    "pose": "uniform_pose_tcn",
    "spatial_dg": "uniform_pose_rgb_ensemble",
    "tuned_fusion": "validation_tuned_fusion",
}


def request_json(url: str, payload: Dict = None, timeout: int = 120) -> Dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="GET" if data is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def sample_raw_rgb_frames(video_path: Path, num_frames: int = 16) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open video for RGB sampling: {video_path}")
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        capture.release()
        raise ValueError(f"Video has no frames: {video_path}")
    start_frame = int(total_frames * 0.08)
    end_frame = int(total_frames * 0.92)
    if end_frame <= start_frame + num_frames:
        start_frame, end_frame = 0, total_frames
    requested = set(
        np.linspace(start_frame, end_frame - 1, num_frames, dtype=int).tolist()
    )
    frames = []
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        if frame_index in requested:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_index += 1
    capture.release()
    if not frames:
        raise ValueError(f"No RGB frames decoded from {video_path}")
    while len(frames) < num_frames:
        frames.append(frames[-1].copy())
    return np.stack(frames[:num_frames])


def load_pose_frames(video_path: Path, max_frames: int = 256) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open video for pose sampling: {video_path}")
    frames = []
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        if frame_index % 5 == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if len(frames) > max_frames:
                capture.release()
                raise ValueError(
                    f"Pose sampling exceeded {max_frames} frames for {video_path}"
                )
        frame_index += 1
    capture.release()
    if not frames:
        raise ValueError(f"No pose frames decoded from {video_path}")
    return np.stack(frames)


def encode_frames(
    frames: Iterable[np.ndarray], jpeg_quality: int = 90
) -> Tuple[List[str], float]:
    encoded = []
    started = time.perf_counter()
    for frame in frames:
        ok, jpeg = cv2.imencode(
            ".jpg",
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
        )
        if not ok:
            raise RuntimeError("JPEG encoding failed.")
        encoded.append(
            "data:image/jpeg;base64,"
            + base64.b64encode(jpeg.tobytes()).decode("ascii")
        )
    return encoded, (time.perf_counter() - started) * 1000.0


def calibrated_probabilities(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    log_probabilities = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
    log_probabilities -= log_probabilities.max(axis=1, keepdims=True)
    values = np.exp(log_probabilities)
    return values / values.sum(axis=1, keepdims=True)


def fit_temperature(probabilities: np.ndarray, labels: np.ndarray) -> float:
    def nll(log_temperature: float) -> float:
        calibrated = calibrated_probabilities(
            probabilities, float(np.exp(log_temperature))
        )
        return float(
            -np.log(np.clip(calibrated[np.arange(len(labels)), labels], 1e-12, 1.0)).mean()
        )

    result = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    if not result.success:
        raise RuntimeError(f"Temperature calibration failed: {result.message}")
    return float(np.exp(result.x))


def expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, bins: int = 15
) -> float:
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = prediction == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        selected = (confidence >= edges[index]) & (
            confidence < edges[index + 1]
            if index < bins - 1
            else confidence <= edges[index + 1]
        )
        if selected.any():
            error += selected.mean() * abs(
                correct[selected].mean() - confidence[selected].mean()
            )
    return float(error)


def accuracy_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    valid_predictions: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    if valid_predictions is None:
        valid_predictions = np.ones(len(labels), dtype=bool)
    predictions = probabilities.argmax(axis=1)
    top_k = min(5, probabilities.shape[1])
    top5 = np.argpartition(probabilities, -top_k, axis=1)[:, -top_k:]
    valid_predictions = np.asarray(valid_predictions, dtype=bool)
    if valid_predictions.shape != labels.shape:
        raise ValueError("valid_predictions must have the same shape as labels.")
    metric_predictions = predictions.copy()
    metric_predictions[~valid_predictions] = -1
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels,
        metric_predictions,
        labels=np.arange(probabilities.shape[1]),
        average="macro",
        zero_division=0,
    )
    return {
        "top1": float((valid_predictions & (predictions == labels)).mean()),
        "top5": float(
            (valid_predictions & (top5 == labels[:, None]).any(axis=1)).mean()
        ),
        "macro_f1": float(macro_f1),
    }


def percentile(values: List[float], value: float) -> float:
    return round(float(np.percentile(values, value)), 3) if values else 0.0


def summarize_gpu_monitor(path: Path) -> Dict:
    columns = ["timestamp", "utilization_gpu_percent", "memory_used_mb", "memory_total_mb"]
    samples = pd.read_csv(
        path,
        header=None,
        names=columns,
        skipinitialspace=True,
    )
    for column in columns[1:]:
        samples[column] = pd.to_numeric(samples[column], errors="coerce")
    samples = samples.dropna(subset=columns[1:])
    if samples.empty:
        raise ValueError(f"No valid GPU samples found in {path}.")
    return {
        "scope": "device-wide nvidia-smi samples; not process-specific",
        "sample_interval_seconds": 1,
        "samples": int(len(samples)),
        "utilization_gpu_percent": {
            "mean": round(float(samples["utilization_gpu_percent"].mean()), 2),
            "p95": round(float(samples["utilization_gpu_percent"].quantile(0.95)), 2),
            "max": round(float(samples["utilization_gpu_percent"].max()), 2),
        },
        "memory_used_mb": {
            "mean": round(float(samples["memory_used_mb"].mean()), 2),
            "max": round(float(samples["memory_used_mb"].max()), 2),
        },
        "monitor_log": str(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8001/api/v1")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpu-utilization-log", type=Path)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--keep-pose-tracker",
        action="store_true",
        help="Diagnostic only: retain MediaPipe tracking state across validation clips.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(MODEL_OUTPUT_NAMES),
        default=["rgb", "pose", "spatial_dg"],
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--write-calibration", action="store_true")
    parser.add_argument("--target-coverage", type=float, default=0.80)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be between 1 and 100.")
    if not 0.0 < args.target_coverage <= 1.0:
        raise ValueError("--target-coverage must be in (0, 1].")
    if args.write_calibration and args.limit is not None:
        raise ValueError("Calibration may only be written from the complete validation split.")

    api_root = args.url.rstrip("/")
    health = request_json(f"{api_root}/health")
    if health.get("status") != "ok":
        raise RuntimeError(f"API health check failed: {health}")
    if "rgb" not in health.get("loaded_models", []):
        raise RuntimeError(f"RGB checkpoint is not loaded by the API: {health}")
    if "spatial_dg" in args.models and "uniform_pose_rgb_ensemble" not in health.get(
        "loaded_models", []
    ):
        raise RuntimeError(f"RGB+Pose TCN ensemble is not loaded by the API: {health}")
    if "tuned_fusion" in args.models and "validation_tuned_fusion" not in health.get(
        "loaded_models", []
    ):
        raise RuntimeError(f"Validation-tuned fusion is not loaded by the API: {health}")
    if "pose" in args.models and "pose" not in health.get("loaded_models", []):
        raise RuntimeError(f"Uniform-pose TCN checkpoints are not loaded by the API: {health}")

    manifest = pd.read_csv(MANIFEST_PATH)
    validation = manifest.loc[manifest["split"].eq("val")].copy().reset_index(drop=True)
    if args.limit is not None:
        if args.limit > len(validation):
            raise ValueError("--limit cannot exceed the validation sample count.")
        validation = (
            validation.sample(n=args.limit, random_state=args.seed)
            .sort_index()
            .reset_index(drop=True)
        )
    checkpoint = torch.load(RGB_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    class_to_idx = {str(name): int(index) for name, index in checkpoint["class_to_idx"].items()}
    for row in validation.itertuples():
        if class_to_idx.get(str(row.gloss_sequence)) != int(row.class_id):
            raise ValueError(
                f"Manifest label/index mismatch for sample {row.sample_id}: "
                f"{row.gloss_sequence} / {row.class_id}"
            )

    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path = output_path.with_suffix(".samples.jsonl")
    cached: Dict[Tuple[str, str], Dict] = {}
    if sample_path.exists():
        with sample_path.open(encoding="utf-8") as source:
            for line in source:
                item = json.loads(line)
                cached[(item["sample_id"], item["model"])] = item
    resumed_sample_count = len(cached)

    start_all = time.perf_counter()
    with sample_path.open("a", encoding="utf-8") as sample_output:
        for row in validation.itertuples():
            sample_id = str(row.sample_id)
            pending = [
                model for model in args.models if (sample_id, model) not in cached
            ]
            if not pending:
                continue
            video_path = ROOT / str(row.video_path)
            if not video_path.is_file():
                raise FileNotFoundError(f"Validation video is missing: {video_path}")
            rgb_frames = sample_raw_rgb_frames(video_path, num_frames=16)
            if rgb_frames is None or not len(rgb_frames) or np.all(rgb_frames == 0):
                raise ValueError(f"Could not sample RGB frames from {video_path}")
            pose_frames = None
            if any(model in pending for model in ("pose", "spatial_dg", "tuned_fusion")):
                pose_frames = load_pose_frames(video_path)
            encoded_rgb, rgb_encode_ms = encode_frames(
                rgb_frames, jpeg_quality=args.jpeg_quality
            )
            encoded_pose, pose_encode_ms = (
                encode_frames(pose_frames) if pose_frames is not None else (None, 0.0)
            )
            payload = {
                "frames": encoded_rgb,
                "models": pending,
                "include_scores": True,
                "reset_pose_tracker": not args.keep_pose_tracker,
            }
            if any(model in ("pose", "spatial_dg", "tuned_fusion") for model in pending):
                payload["pose_frames"] = encoded_pose
            encoded_payload = json.dumps(payload).encode("utf-8")
            api_request = urllib.request.Request(
                f"{api_root}/webcam/predict-frames",
                data=encoded_payload,
                headers={"Content-Type": "application/json"},
            )
            request_started = time.perf_counter()
            with urllib.request.urlopen(api_request, timeout=180) as response:
                api_result = json.loads(response.read().decode("utf-8"))
            roundtrip_ms = (time.perf_counter() - request_started) * 1000.0
            predictions = api_result.get("predictions")
            if api_result.get("status") != "ok" or not isinstance(predictions, dict):
                raise RuntimeError(
                    f"API rejected {sample_id}: {api_result.get('message', api_result)}"
                )
            for model in pending:
                result = predictions.get(model)
                if not isinstance(result, dict):
                    raise RuntimeError(
                        f"API omitted {model} prediction for {sample_id}."
                    )
                raw_probabilities = result.get("raw_class_probabilities")
                prediction_status = result.get("status", "recognized")
                if prediction_status == "no_match":
                    raw_probabilities = [0.0] * 420
                elif not isinstance(raw_probabilities, list) or len(raw_probabilities) != 420:
                    raise RuntimeError(
                        f"API did not return 420 raw probabilities for {sample_id}/{model}."
                    )
                item = {
                    "sample_id": sample_id,
                    "expected_class_id": int(row.class_id),
                    "expected_gloss": str(row.gloss_sequence),
                    "model": model,
                    "model_used": result["model_used"],
                    "prediction_status": prediction_status,
                    "raw_class_probabilities": raw_probabilities,
                    "raw_confidence": result["raw_confidence"],
                    "preprocessing_ms": result["preprocessing_latency_ms"],
                    "model_inference_ms": result["model_inference_latency_ms"],
                    "server_latency_ms": result["latency_ms"],
                    "request_roundtrip_ms": roundtrip_ms,
                    "rgb_encode_ms": rgb_encode_ms,
                    "pose_encode_ms": pose_encode_ms if model != "rgb" else 0.0,
                    "payload_bytes": len(encoded_payload),
                    "frames_received": result["frames_received"],
                    "pose_frames_received": result.get("pose_frames_received", 0),
                    "warmup": not any(
                        cached_item["model"] == model for cached_item in cached.values()
                    ),
                }
                sample_output.write(json.dumps(item, ensure_ascii=False) + "\n")
                sample_output.flush()
                cached[(sample_id, model)] = item

    result_models = {}
    calibration_models = {}
    for model in args.models:
        items = [cached[(str(row.sample_id), model)] for row in validation.itertuples()]
        labels = np.asarray([item["expected_class_id"] for item in items], dtype=np.int64)
        raw_probabilities = np.asarray(
            [item["raw_class_probabilities"] for item in items], dtype=np.float64
        )
        valid_predictions = np.asarray(
            [item.get("prediction_status", "recognized") != "no_match" for item in items],
            dtype=bool,
        )
        if not valid_predictions.any():
            raise RuntimeError(f"No valid predictions were returned for model {model}.")
        timed_items = [item for item in items if not item["warmup"]]
        request_times = [float(item["request_roundtrip_ms"]) for item in timed_items]
        preprocessing_times = [float(item["preprocessing_ms"]) for item in timed_items]
        inference_times = [float(item["model_inference_ms"]) for item in timed_items]
        server_times = [float(item["server_latency_ms"]) for item in timed_items]
        encoding_times = [
            float(item["rgb_encode_ms"]) + float(item["pose_encode_ms"])
            for item in items
        ]
        raw_metrics = accuracy_metrics(
            raw_probabilities, labels, valid_predictions
        )
        conditional_raw_metrics = accuracy_metrics(
            raw_probabilities[valid_predictions], labels[valid_predictions]
        )
        temperature = fit_temperature(
            raw_probabilities[valid_predictions], labels[valid_predictions]
        )
        calibrated = calibrated_probabilities(raw_probabilities, temperature)
        confidence = calibrated.max(axis=1)
        threshold = float(
            np.quantile(
                confidence[valid_predictions], 1.0 - args.target_coverage
            )
        )
        accepted = valid_predictions & (confidence >= threshold)
        calibration_models[MODEL_OUTPUT_NAMES[model]] = {
            "temperature": temperature,
            "threshold": threshold,
            "target_coverage": args.target_coverage,
            "target_coverage_population": "valid_predictions",
            "calibration_samples": int(valid_predictions.sum()),
        }
        selective_metrics = accuracy_metrics(calibrated[accepted], labels[accepted])
        total_requests = len(items)
        result_models[model] = {
            "model_used": items[-1]["model_used"],
            "samples": total_requests,
            "no_match_samples": int((~valid_predictions).sum()),
            "prediction_coverage": float(valid_predictions.mean()),
            "accuracy": raw_metrics,
            "accuracy_on_predictions": conditional_raw_metrics,
            "calibration": {
                "temperature": temperature,
                "abstention_threshold": threshold,
                "target_coverage": args.target_coverage,
                "target_coverage_population": "valid_predictions",
                "actual_coverage": float(accepted.mean()),
                "coverage_among_predictions": float(
                    accepted.sum() / valid_predictions.sum()
                ),
                "selective_accuracy": float(
                    (calibrated.argmax(axis=1)[accepted] == labels[accepted]).mean()
                ),
                "selective_macro_f1": selective_metrics["macro_f1"],
                "raw_ece": expected_calibration_error(
                    raw_probabilities[valid_predictions], labels[valid_predictions]
                ),
                "calibrated_ece": expected_calibration_error(
                    calibrated[valid_predictions], labels[valid_predictions]
                ),
            },
            "latency_ms": {
                "request_to_response_p50": percentile(request_times, 50),
                "request_to_response_p95": percentile(request_times, 95),
                "server_preprocess_p50": percentile(preprocessing_times, 50),
                "server_preprocess_p95": percentile(preprocessing_times, 95),
                "model_inference_p50": percentile(inference_times, 50),
                "model_inference_p95": percentile(inference_times, 95),
                "server_total_p50": percentile(server_times, 50),
                "server_total_p95": percentile(server_times, 95),
                "client_frame_encoding_p50": percentile(encoding_times, 50),
            },
            "throughput_requests_per_second": (
                round(len(request_times) / (sum(request_times) / 1000.0), 3)
                if request_times and sum(request_times) > 0
                else 0.0
            ),
            "request_latency_samples_excluding_one_cold_warmup": len(request_times),
        }

    health_after = request_json(f"{api_root}/health")
    result = {
        "benchmark": "recorded-video replay through the webcam HTTP API",
        "comparison_protocol": (
            "Each validation clip is sent in one multi-model API request; the RGB "
            "frames and pose landmarks are reused across requested model predictions."
        ),
        "request_latency_interpretation": (
            "Per-model request-to-response and throughput values refer to the shared "
            "multi-model API call, not isolated single-model latency. Use the separate "
            "stream replay benchmark for isolated route latency."
        ),
        "split": "val",
        "frozen_test_used": False,
        "validation_samples_available": int(
            len(pd.read_csv(MANIFEST_PATH).query("split == 'val'"))
        ),
        "validation_samples_evaluated": len(validation),
        "complete_validation_split": args.limit is None,
        "validation_subset_seed": args.seed if args.limit is not None else None,
        "pose_tracker_reset_between_clips": not args.keep_pose_tracker,
        "live_camera_capture_included": False,
        "stream_window": {
            "rgb_training_samples": 16,
            "rgb_sampling": "uniform 16 frames from the central 8%-92% of the clip; raw RGB frames sent for API-side crop/resize",
            "jpeg_quality": args.jpeg_quality,
            "pose_training_sampling": "all frames at source indices 0, 5, 10, ...; uniform interpolation to 32 features",
            "pose_landmark_model_complexity": 2,
            "landmark_order": "33 pose, 21 left hand, 21 right hand",
            "normalization": "train_pose_temporal_uniform_v4.uniform_normalize",
        },
        "device": health.get("device"),
        "gpu_name": health.get("gpu_name"),
        "gpu_peak_memory_allocated_mb": health_after.get(
            "gpu_peak_memory_allocated_mb"
        ),
        "gpu_monitoring": (
            summarize_gpu_monitor(args.gpu_utilization_log)
            if args.gpu_utilization_log
            else None
        ),
        "models": result_models,
        "resumed_existing_sample_results": resumed_sample_count,
        "runtime_seconds_this_invocation": round(time.perf_counter() - start_all, 3),
        "raw_per_sample_path": str(sample_path.relative_to(ROOT)),
        "calibration_write_requested": args.write_calibration,
    }
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.write_calibration:
        calibration_path = ROOT / "research_reports" / "webcam_confidence_calibration.json"
        calibration_protocol = (
            "Temperature scaling is fit on valid predictions on the complete "
            "validation split; thresholds target 80% coverage among valid predictions. "
            "No-hand clips remain abstentions."
        )
        existing_calibration = (
            json.loads(calibration_path.read_text(encoding="utf-8"))
            if calibration_path.exists()
            else {"models": {}}
        )
        existing_calibration["protocol"] = calibration_protocol
        existing_calibration.setdefault("models", {}).update(calibration_models)
        calibration_path.write_text(
            json.dumps(existing_calibration, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        result["calibration_path"] = str(calibration_path.relative_to(ROOT))
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
