#!/usr/bin/env python3
"""
backend_app.py
Unified Flask Backend API for Full-Stack Vietnamese Sign Language (VSL) Demo:
  1. Video-to-Text (isolated clip & continuous sliding-window)
  2. Text-to-Video / AI Skeleton Avatar (honest 420-gloss dataset lookup + ffmpeg/OpenCV rendering)
  3. Real-time Webcam Inference (browser getUserMedia frame-batch streaming + local /dev/video check)
  4. Serves the Frontend web application from frontend/
"""

import base64
import json
import os
import re
import subprocess
import tempfile
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request, send_from_directory

import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.training.train_sign_recognition_model import TransferVSLClassifier, sample_video_frames
from scripts.training.train_skeleton_stgcn_v2 import AnatomicalSTGCN, normalize_and_enrich_skeleton
from scripts.training.train_skeleton_stgcn_dg import augment_and_normalize
from scripts.training.train_pose_temporal_transformer import PoseTemporalTCN
from scripts.training.train_pose_temporal_uniform_v4 import uniform_normalize
from src.models.fusion.fusion import CrossModalFusionVSL
from src.linguistics.grammar_engine import VSLGrammarEngine
from src.linguistics.sentence_to_gloss import (
    VietnameseToGlossConverter,
    normalize_gloss_lookup_text,
)
from src.runtime.webcam_streaming import WebcamPoseSessionCache, WebcamStreamSmoother

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RGB_CKPT_PATH = ROOT / "checkpoints_combined_resnet50" / "sign_model_best.pt"
# The Spatial-DG checkpoint is the strongest verified signer-independent
# recognizer in this repository.  Keep the v2 path only as a compatibility
# fallback for installations that have not yet copied the selected checkpoint.
STGCN_HAND_FIXED_CKPT_PATH = ROOT / "checkpoints_skeleton" / "stgcn_dg_handfix_spatial_seed42_best.pt"
STGCN_SPATIAL_LEGACY_CKPT_PATH = ROOT / "checkpoints_skeleton" / "stgcn_dg_best_spatial_seed42_best.pt"
STGCN_SPATIAL_CKPT_PATH = (
    STGCN_HAND_FIXED_CKPT_PATH
    if STGCN_HAND_FIXED_CKPT_PATH.exists()
    else STGCN_SPATIAL_LEGACY_CKPT_PATH
)
STGCN_V2_CKPT_PATH = ROOT / "checkpoints_skeleton" / "skeleton_stgcn_v2_best.pt"
STGCN_ENSEMBLE_CKPT_PATHS = [
    ROOT / "checkpoints_phase5a2" / f"phase5a2_C2_bal_softmax_ls005_seed{seed}_best.pt"
    for seed in (42, 123, 2024)
]
TCN_ENSEMBLE_CKPT_PATHS = [
    ROOT / "checkpoints_temporal_transformer" / "tcn" / f"pose_temporal_tcn_seed{seed}_best.pt"
    for seed in (42, 123, 2024)
]
UNIFORM_POSE_TCN_HAND_FIXED_CKPT_PATHS = [
    ROOT / "research_checkpoints" / "pose_temporal_uniform_v4_handfix" / f"pose_temporal_uniform_v4_seed{seed}_best.pt"
    for seed in (42, 123)
]
UNIFORM_POSE_TCN_LEGACY_CKPT_PATHS = [
    ROOT / "research_checkpoints" / "pose_temporal_uniform_v4" / f"pose_temporal_uniform_v4_seed{seed}_best.pt"
    for seed in (42, 123)
]
UNIFORM_POSE_TCN_CKPT_PATHS = (
    UNIFORM_POSE_TCN_HAND_FIXED_CKPT_PATHS
    if all(path.exists() for path in UNIFORM_POSE_TCN_HAND_FIXED_CKPT_PATHS)
    else UNIFORM_POSE_TCN_LEGACY_CKPT_PATHS
)
FUSION_CKPT_PATH = ROOT / "checkpoints_fusion" / "fusion_viesign10k_best.pt"
ISLR_MANIFEST_PATH = ROOT / "data" / "processed" / "islr_manifest.csv"
TEXT_TO_SIGN_MANIFEST_PATH = ROOT / "data" / "processed" / "text_to_sign_manifest.csv"
TEXT_TO_SIGN_SKELETON_MANIFEST_PATH = ROOT / "data" / "processed" / "text_to_sign_skeleton_manifest.csv"
SKEL_MANIFEST_PATH = ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv"
WEBCAM_CALIBRATION_PATH = ROOT / "research_reports" / "webcam_confidence_calibration.json"
FRONTEND_DIR = ROOT / "frontend"
STATIC_OUT_DIR = FRONTEND_DIR / "static"
STATIC_OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIDENCE_THRESHOLD = 0.30
MIN_WEBCAM_FRAMES = 3
WEBCAM_POSE_FRAME_STRIDE = 4
RGB_ENSEMBLE_WEIGHT = 0.60
RGB_TCN_WEIGHT = 0.75
UNIFORM_RGB_WEIGHT = 0.60
UNIFORM_POSE_WEIGHT = 0.40
TUNED_RGB_WEIGHT = 0.50
TUNED_STGCN_WEIGHT = 0.10
TUNED_POSE_TCN_WEIGHT = 0.40
TEXT_GLOSS_ALIASES = {"yêu": "thương yêu"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def sample_webcam_pose_frames(
    frames_rgb: np.ndarray,
    stride: int = WEBCAM_POSE_FRAME_STRIDE,
) -> np.ndarray:
    if stride < 1:
        raise ValueError("Pose frame stride must be positive.")
    sampled = frames_rgb[::stride]
    return sampled if len(sampled) >= MIN_WEBCAM_FRAMES else frames_rgb


# Skeleton connections for the stylized 2D keypoint avatar (MediaPipe 75 landmarks)
POSE_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (0, 11), (0, 12),
]
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


class VSLBackendService:
    """Manages checkpoints, MediaPipe extractor, dataset gloss-to-media index, and inference."""

    def __init__(
        self,
        rgb_ckpt_path: Path = RGB_CKPT_PATH,
        fusion_ckpt_path: Path = FUSION_CKPT_PATH,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.grammar = VSLGrammarEngine()

        if not rgb_ckpt_path.exists():
            raise FileNotFoundError(f"RGB checkpoint not found: {rgb_ckpt_path}")

        ckpt = torch.load(rgb_ckpt_path, map_location="cpu", weights_only=False)
        self.num_classes = int(ckpt["num_classes"])
        self.hidden_dim = int(ckpt.get("hidden_dim", 256))
        self.backbone = ckpt.get("backbone", "resnet50")
        self.frame_size = int(ckpt.get("frame_size", 224))
        self.num_frames = int(ckpt.get("num_frames", 16))
        self.pose_seq_len = 32
        # Fit on the complete validation webcam replay split, never on test clips.
        self.confidence_calibration = {
            "rgb": {"temperature": 1.0, "threshold": CONFIDENCE_THRESHOLD},
            "uniform_pose_tcn": {"temperature": 1.0, "threshold": CONFIDENCE_THRESHOLD},
            "uniform_pose_rgb_ensemble": {"temperature": 1.0, "threshold": CONFIDENCE_THRESHOLD},
            "rgb_pose_tcn_ensemble": {"temperature": 1.0, "threshold": CONFIDENCE_THRESHOLD},
            "fusion": {"temperature": 1.0, "threshold": CONFIDENCE_THRESHOLD},
            "late_fusion": {"temperature": 1.0, "threshold": CONFIDENCE_THRESHOLD},
            "validation_tuned_fusion": {"temperature": 0.599818, "threshold": 0.152332},
        }
        if WEBCAM_CALIBRATION_PATH.exists():
            calibration = json.loads(WEBCAM_CALIBRATION_PATH.read_text(encoding="utf-8"))
            for model_name, values in calibration.get("models", {}).items():
                temperature = float(values["temperature"])
                threshold = float(values["threshold"])
                if temperature <= 0.0 or not 0.0 <= threshold <= 1.0:
                    raise ValueError(f"Invalid webcam calibration for model {model_name}.")
                self.confidence_calibration[model_name] = {
                    "temperature": temperature,
                    "threshold": threshold,
                }
        self.class_to_idx: Dict[str, int] = ckpt["class_to_idx"]
        self.idx_to_class: Dict[int, str] = {int(v): k for k, v in self.class_to_idx.items()}

        self.rgb_model = TransferVSLClassifier(
            num_classes=self.num_classes,
            hidden_dim=self.hidden_dim,
            dropout=0.0,
            backbone=self.backbone,
        )
        self.rgb_model.load_state_dict({k: v.float() for k, v in ckpt["model_state_dict"].items()})
        self.rgb_model.to(self.device).eval()

        # Optional Fusion & AnatomicalSTGCN_v2 models
        self.fusion_model: Optional[CrossModalFusionVSL] = None
        if fusion_ckpt_path.exists():
            f_ckpt = torch.load(fusion_ckpt_path, map_location="cpu", weights_only=False)
            self.fusion_model = CrossModalFusionVSL(num_classes=self.num_classes)
            self.fusion_model.load_state_dict({k: v.float() for k, v in f_ckpt["model_state_dict"].items()})
            self.fusion_model.to(self.device).eval()

        self.stgcn_v2_model: Optional[AnatomicalSTGCN] = None
        self.stgcn_ensemble_models: List[AnatomicalSTGCN] = []
        self.stgcn_checkpoint: Optional[Path] = None
        self.stgcn_hand_visibility_repaired = False
        self.skeleton_checkpoint = STGCN_SPATIAL_CKPT_PATH if STGCN_SPATIAL_CKPT_PATH.exists() else STGCN_V2_CKPT_PATH
        if STGCN_HAND_FIXED_CKPT_PATH.exists():
            s_ckpt = torch.load(
                STGCN_HAND_FIXED_CKPT_PATH, map_location="cpu", weights_only=False
            )
            self.stgcn_v2_model = AnatomicalSTGCN(
                num_classes=self.num_classes, in_channels=7
            )
            self.stgcn_v2_model.load_state_dict(
                {k: v.float() for k, v in s_ckpt["model_state_dict"].items()}
            )
            self.stgcn_v2_model.to(self.device).eval()
            self.skeleton_checkpoint = STGCN_HAND_FIXED_CKPT_PATH
            self.stgcn_checkpoint = STGCN_HAND_FIXED_CKPT_PATH
            self.stgcn_hand_visibility_repaired = bool(
                s_ckpt.get("hand_keypoints_repaired", False)
            )
        elif all(path.exists() for path in STGCN_ENSEMBLE_CKPT_PATHS):
            stgcn_checkpoint_flags = []
            for path in STGCN_ENSEMBLE_CKPT_PATHS:
                s_ckpt = torch.load(path, map_location="cpu", weights_only=False)
                model = AnatomicalSTGCN(num_classes=self.num_classes, in_channels=7)
                model.load_state_dict({k: v.float() for k, v in s_ckpt["model_state_dict"].items()})
                self.stgcn_ensemble_models.append(model.to(self.device).eval())
                stgcn_checkpoint_flags.append(
                    bool(s_ckpt.get("hand_keypoints_repaired", False))
                )
            self.stgcn_v2_model = self.stgcn_ensemble_models[0]
            self.skeleton_checkpoint = STGCN_ENSEMBLE_CKPT_PATHS[0]
            self.stgcn_checkpoint = STGCN_ENSEMBLE_CKPT_PATHS[0]
            self.stgcn_hand_visibility_repaired = all(stgcn_checkpoint_flags)
        elif self.skeleton_checkpoint.exists():
            s_ckpt = torch.load(self.skeleton_checkpoint, map_location="cpu", weights_only=False)
            self.stgcn_v2_model = AnatomicalSTGCN(num_classes=self.num_classes, in_channels=7)
            self.stgcn_v2_model.load_state_dict({k: v.float() for k, v in s_ckpt["model_state_dict"].items()})
            self.stgcn_v2_model.to(self.device).eval()
            self.stgcn_checkpoint = self.skeleton_checkpoint
            self.stgcn_hand_visibility_repaired = bool(
                s_ckpt.get("hand_keypoints_repaired", False)
            )

        self.uniform_pose_tcn_models: List[PoseTemporalTCN] = []
        self.temporal_tcn_models: List[PoseTemporalTCN] = []
        self.uniform_pose_hand_visibility_repaired = False
        if all(path.exists() for path in UNIFORM_POSE_TCN_CKPT_PATHS):
            uniform_pose_checkpoint_flags = []
            for path in UNIFORM_POSE_TCN_CKPT_PATHS:
                tcn_ckpt = torch.load(path, map_location="cpu", weights_only=False)
                model = PoseTemporalTCN(num_classes=self.num_classes)
                model.load_state_dict(tcn_ckpt["model_state_dict"])
                self.uniform_pose_tcn_models.append(model.to(self.device).eval())
                uniform_pose_checkpoint_flags.append(
                    bool(tcn_ckpt.get("hand_keypoints_repaired", False))
                )
            self.skeleton_checkpoint = UNIFORM_POSE_TCN_CKPT_PATHS[0]
            self.uniform_pose_hand_visibility_repaired = all(
                uniform_pose_checkpoint_flags
            )
        elif all(path.exists() for path in TCN_ENSEMBLE_CKPT_PATHS):
            for path in TCN_ENSEMBLE_CKPT_PATHS:
                tcn_ckpt = torch.load(path, map_location="cpu", weights_only=False)
                model = PoseTemporalTCN(num_classes=self.num_classes)
                model.load_state_dict(tcn_ckpt["model_state_dict"])
                self.temporal_tcn_models.append(model.to(self.device).eval())
            self.skeleton_checkpoint = TCN_ENSEMBLE_CKPT_PATHS[0]

        self._holistic = None
        self.gloss_media = self._build_gloss_media_index()
        self.gloss_lookup = {
            normalize_gloss_lookup_text(gloss): gloss
            for gloss in self.gloss_media
        }
        self._sentence_converter = VietnameseToGlossConverter(
            self.grammar.lexicon,
            self.gloss_media,
            TEXT_GLOSS_ALIASES,
        )

    @staticmethod
    def _create_holistic():
        return mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    @staticmethod
    def _create_realtime_holistic():
        return mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=0.45,
            min_tracking_confidence=0.45,
        )

    @staticmethod
    def _interpolate_missing_keypoints(kp: np.ndarray, max_gap: int = 4) -> np.ndarray:
        """Linearly interpolates short missing-landmark dropouts to prevent velocity spikes."""
        kp = np.asarray(kp, dtype=np.float32).copy()
        if kp.ndim != 3 or kp.shape[0] < 3:
            return kp
        num_frames, num_joints, _ = kp.shape
        valid_mask = (kp[:, :, 2] > 0.1) | (np.abs(kp[:, :, 0]) > 1e-6) | (np.abs(kp[:, :, 1]) > 1e-6)
        for j in range(num_joints):
            v = valid_mask[:, j]
            if np.all(v) or not np.any(v):
                continue
            valid_idx = np.where(v)[0]
            for a, b in zip(valid_idx[:-1], valid_idx[1:]):
                gap = b - a - 1
                if 0 < gap <= max_gap:
                    for k in range(1, gap + 1):
                        alpha = k / (gap + 1)
                        kp[a + k, j, :2] = (1.0 - alpha) * kp[a, j, :2] + alpha * kp[b, j, :2]
                        kp[a + k, j, 2] = (1.0 - alpha) * kp[a, j, 2] + alpha * kp[b, j, 2]
        return kp

    @staticmethod
    def _trim_active_signing_segment(
        frames_rgb: np.ndarray,
        pose_keypoints: Optional[np.ndarray] = None,
        min_frames: int = 10,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Trims leading/trailing idle frames using hand presence & wrist motion."""
        total = len(frames_rgb)
        if pose_keypoints is None or len(pose_keypoints) == 0 or total <= min_frames:
            return frames_rgb, pose_keypoints
        kp = np.asarray(pose_keypoints, dtype=np.float32)
        n_kp = len(kp)
        hands = kp[:, 33:75]
        hand_present = np.any((hands[:, :, 2] > 0.1) | (np.abs(hands[:, :, :2]) > 1e-6).any(axis=-1), axis=1)
        if not np.any(hand_present):
            return frames_rgb, kp
        wrists = kp[:, [15, 16], :2]
        motion = np.zeros(n_kp, dtype=np.float32)
        if n_kp > 1:
            motion[1:] = np.linalg.norm(wrists[1:] - wrists[:-1], axis=-1).mean(axis=-1)
        active = hand_present & (motion >= 0.004)
        active_idx = np.where(active)[0]
        if len(active_idx) == 0:
            active_idx = np.where(hand_present)[0]
        kp_start = max(0, int(active_idx[0]) - 1)
        kp_end = min(n_kp, int(active_idx[-1]) + 2)
        if n_kp == total:
            if kp_end - kp_start < min_frames:
                center = (kp_start + kp_end) // 2
                kp_start = max(0, center - min_frames // 2)
                kp_end = min(total, kp_start + min_frames)
                kp_start = max(0, kp_end - min_frames)
            return frames_rgb[kp_start:kp_end], kp[kp_start:kp_end]
        # When pose_keypoints is strided relative to frames_rgb, map indices proportionally
        f_start = max(0, int(round(kp_start * total / n_kp)))
        f_end = min(total, int(round(kp_end * total / n_kp)))
        if f_end - f_start < min_frames:
            return frames_rgb, kp
        return frames_rgb[f_start:f_end], kp[kp_start:kp_end]

    @property
    def holistic(self):
        if self._holistic is None:
            self._holistic = self._create_holistic()
        return self._holistic

    def _reset_holistic(self) -> None:
        if self._holistic is not None:
            self._holistic.close()
            self._holistic = None

    @staticmethod
    def _close_holistic_tracker(tracker) -> None:
        tracker.close()

    @staticmethod
    def _extract_keypoints(tracker, rgb: np.ndarray) -> np.ndarray:
        res = tracker.process(rgb)
        kp = np.zeros((75, 3), dtype=np.float32)
        if res.pose_landmarks:
            for i, lm in enumerate(res.pose_landmarks.landmark[:33]):
                kp[i] = (lm.x, lm.y, getattr(lm, "visibility", 1.0))
        if res.left_hand_landmarks:
            for i, lm in enumerate(res.left_hand_landmarks.landmark[:21]):
                kp[33 + i] = (lm.x, lm.y, getattr(lm, "visibility", 1.0))
        if res.right_hand_landmarks:
            for i, lm in enumerate(res.right_hand_landmarks.landmark[:21]):
                kp[54 + i] = (lm.x, lm.y, getattr(lm, "visibility", 1.0))
        return kp

    def _build_gloss_media_index(self) -> Dict[str, Dict[str, str]]:
        index: Dict[str, Dict[str, str]] = {}
        manifest_path = (
            TEXT_TO_SIGN_MANIFEST_PATH
            if TEXT_TO_SIGN_MANIFEST_PATH.is_file()
            else ISLR_MANIFEST_PATH
        )
        if not manifest_path.is_file():
            return index
        rgb_df = pd.read_csv(manifest_path, dtype=str).fillna("")
        skel_map = {}
        for skeleton_manifest in (
            SKEL_MANIFEST_PATH,
            TEXT_TO_SIGN_SKELETON_MANIFEST_PATH,
        ):
            if not skeleton_manifest.is_file():
                continue
            s_df = pd.read_csv(skeleton_manifest, dtype=str).fillna("")
            if {"sample_id", "skeleton_path"}.issubset(s_df.columns):
                for _, skeleton_row in s_df.iterrows():
                    sample_id = str(skeleton_row["sample_id"]).strip()
                    skeleton_path = str(skeleton_row["skeleton_path"]).strip()
                    if sample_id and skeleton_path:
                        skel_map.setdefault(sample_id, skeleton_path)

        for _, row in rgb_df.iterrows():
            gloss = unicodedata.normalize(
                "NFC", str(row.get("gloss", row.get("gloss_sequence", "")))
            ).strip().lower()
            v_rel = str(row.get("video_path", "")).strip()
            sid = str(row.get("sample_id", "")).strip()
            s_rel = skel_map.get(sid, "")
            if not gloss or gloss in index:
                continue
            v_abs = ROOT / v_rel
            if v_abs.is_file():
                index[gloss] = {
                    "video_path": str(v_abs),
                    "skeleton_path": str(ROOT / s_rel) if s_rel and (ROOT / s_rel).exists() else "",
                    "sample_id": sid,
                    "source": str(row.get("source", "VieSign-10K")).strip() or "VieSign-10K",
                    "license": str(row.get("license", "not_stated_in_local_metadata")).strip(),
                }
        return index

    def _frames_to_rgb_tensor(self, frames_rgb: np.ndarray) -> torch.Tensor:
        if len(frames_rgb) == 0:
            raise ValueError("At least one RGB frame is required.")
        if len(frames_rgb) != self.num_frames:
            indices = np.linspace(0, len(frames_rgb) - 1, self.num_frames).round().astype(int)
            frames_rgb = frames_rgb[indices]
        prepared = []
        for frame in frames_rgb:
            height, width = frame.shape[:2]
            side = min(height, width)
            top = (height - side) // 2
            left = (width - side) // 2
            cropped = frame[top:top + side, left:left + side]
            prepared.append(cv2.resize(cropped, (self.frame_size, self.frame_size)))
        frames = np.stack(prepared).astype(np.float32) / 255.0
        norm = (frames - MEAN) / STD
        return torch.from_numpy(norm).permute(0, 3, 1, 2).unsqueeze(0).to(self.device)

    def _frames_to_skel_tensor(
        self,
        frames_rgb: np.ndarray,
        seq_len: int = 32,
        preserve_sequence: bool = False,
    ) -> torch.Tensor:
        seq = []
        frames_to_process = frames_rgb if preserve_sequence else frames_rgb[:seq_len]
        for rgb in frames_to_process:
            seq.append(self._extract_keypoints(self.holistic, rgb))
        arr = np.stack(seq) if seq else np.zeros((1, 75, 3), dtype=np.float32)
        if not preserve_sequence:
            if arr.shape[0] < seq_len:
                pad = np.zeros((seq_len - arr.shape[0], 75, 3), dtype=np.float32)
                arr = np.concatenate([arr, pad], axis=0)
            else:
                arr = arr[:seq_len]
        return torch.from_numpy(arr).unsqueeze(0).to(self.device)

    @staticmethod
    def _has_detected_hands(keypoints: np.ndarray) -> bool:
        keypoints = np.asarray(keypoints)
        if keypoints.ndim != 3 or keypoints.shape[1:] != (75, 3):
            return False
        hands = keypoints[:, 33:75]
        if np.any(hands[:, :, 2] > 0.1):
            return True
        # Training extraction stores hand coordinates but may leave visibility at zero.
        coordinates = hands[:, :, :2]
        return bool(
            np.any(np.isfinite(coordinates) & (np.abs(coordinates) > 1e-6))
        )

    @staticmethod
    def _detected_hand_sides(keypoints: np.ndarray) -> Dict[str, bool]:
        keypoints = np.asarray(keypoints)
        if keypoints.ndim != 3 or keypoints.shape[1:] != (75, 3):
            return {"left": False, "right": False}
        detected = {}
        for side, offset in (("left", 33), ("right", 54)):
            hand = keypoints[:, offset:offset + 21]
            detected[side] = bool(
                np.any(hand[:, :, 2] > 0.1)
                or np.any(
                    np.isfinite(hand[:, :, :2])
                    & (np.abs(hand[:, :, :2]) > 1e-6)
                )
            )
        return detected

    @staticmethod
    def _no_match_result(model_used: str, started_at: float) -> Dict:
        return {
            "status": "no_match",
            "gloss": "",
            "confidence": 0.0,
            "raw_confidence": 0.0,
            "vietnamese": "",
            "top3": [],
            "top5": [],
            "latency_ms": round((time.perf_counter() - started_at) * 1000.0, 2),
            "preprocessing_latency_ms": 0.0,
            "model_inference_latency_ms": 0.0,
            "model_used": model_used,
        }

    def _sample_pose_video_frames(self, video_path: str) -> np.ndarray:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Could not open video for pose extraction: {video_path}")
        frames = []
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if frame_index % 5 == 0:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_index += 1
        capture.release()
        if not frames:
            raise ValueError("Video does not contain decodable frames for pose extraction.")
        return np.stack(frames)

    def predict_from_rgb_frames(
        self,
        frames_rgb: np.ndarray,
        model_type: str = "tuned_fusion",
        include_scores: bool = False,
        pose_frames_rgb: Optional[np.ndarray] = None,
        pose_keypoints: Optional[np.ndarray] = None,
        reject_no_hands: bool = False,
        allowed_glosses: Optional[List[str]] = None,
    ) -> Dict:
        t0 = time.perf_counter()
        rgb_tensor = (
            None if model_type == "pose" else self._frames_to_rgb_tensor(frames_rgb)
        )
        pose_frames_rgb = frames_rgb if pose_frames_rgb is None else pose_frames_rgb
        used_model = "rgb"
        preprocessing_done = time.perf_counter()
        with torch.no_grad():
            if model_type == "pose":
                if not self.uniform_pose_tcn_models:
                    raise FileNotFoundError("Uniform-pose TCN checkpoints are not loaded.")
                raw_kp = (
                    np.asarray(pose_keypoints, dtype=np.float32)
                    if pose_keypoints is not None
                    else self._frames_to_skel_tensor(
                        pose_frames_rgb, preserve_sequence=True
                    ).squeeze(0).cpu().numpy()
                )
                if reject_no_hands and not self._has_detected_hands(raw_kp):
                    return self._no_match_result("uniform_pose_tcn", t0)
                enriched = uniform_normalize(
                    raw_kp,
                    seq_len=self.pose_seq_len,
                    repair_hand_visibility=self.uniform_pose_hand_visibility_repaired,
                )
                skel_in = torch.from_numpy(enriched).unsqueeze(0).to(self.device)
                preprocessing_done = time.perf_counter()
                logits = torch.stack(
                    [model(skel_in) for model in self.uniform_pose_tcn_models]
                ).mean(0)
                probs = F.softmax(logits, dim=1)[0].cpu().numpy()
                used_model = "uniform_pose_tcn"
            elif model_type == "tuned_fusion":
                if self.stgcn_v2_model is None or not self.uniform_pose_tcn_models:
                    raise FileNotFoundError(
                        "Validation-tuned RGB/ST-GCN/Pose-TCN checkpoints are not loaded."
                    )
                assert rgb_tensor is not None
                raw_kp = (
                    np.asarray(pose_keypoints, dtype=np.float32)
                    if pose_keypoints is not None
                    else self._frames_to_skel_tensor(
                        pose_frames_rgb, preserve_sequence=True
                    ).squeeze(0).cpu().numpy()
                )
                if reject_no_hands and not self._has_detected_hands(raw_kp):
                    return self._no_match_result("validation_tuned_fusion", t0)
                stgcn_in = torch.from_numpy(
                    augment_and_normalize(
                        raw_kp,
                        seq_len=self.pose_seq_len,
                        is_train=False,
                        aug_mode="none",
                        repair_hand_visibility=self.stgcn_hand_visibility_repaired,
                    )
                ).unsqueeze(0).to(self.device)
                pose_tcn_in = torch.from_numpy(
                    uniform_normalize(
                        raw_kp,
                        seq_len=self.pose_seq_len,
                        repair_hand_visibility=self.uniform_pose_hand_visibility_repaired,
                    )
                ).unsqueeze(0).to(self.device)
                preprocessing_done = time.perf_counter()
                p_rgb = F.softmax(self.rgb_model(rgb_tensor), dim=1)
                p_stgcn = F.softmax(self.stgcn_v2_model(stgcn_in), dim=1)
                pose_logits = torch.stack(
                    [model(pose_tcn_in) for model in self.uniform_pose_tcn_models]
                ).mean(0)
                p_pose_tcn = F.softmax(pose_logits, dim=1)
                probs = (
                    TUNED_RGB_WEIGHT * p_rgb
                    + TUNED_STGCN_WEIGHT * p_stgcn
                    + TUNED_POSE_TCN_WEIGHT * p_pose_tcn
                )[0].cpu().numpy()
                used_model = "validation_tuned_fusion"
            elif model_type == "late_fusion":
                if self.stgcn_v2_model is None:
                    raise FileNotFoundError("AnatomicalSTGCN_v2 checkpoint is not loaded.")
                assert rgb_tensor is not None
                raw_kp = (
                    np.asarray(pose_keypoints, dtype=np.float32)
                    if pose_keypoints is not None
                    else self._frames_to_skel_tensor(pose_frames_rgb).squeeze(0).cpu().numpy()
                )
                if reject_no_hands and not self._has_detected_hands(raw_kp):
                    return self._no_match_result("late_fusion", t0)
                enriched = normalize_and_enrich_skeleton(raw_kp, seq_len=32, is_train=False)
                skel_in = torch.from_numpy(enriched).unsqueeze(0).to(self.device)
                preprocessing_done = time.perf_counter()
                p_rgb = F.softmax(self.rgb_model(rgb_tensor), dim=1)
                p_skel = F.softmax(self.stgcn_v2_model(skel_in), dim=1)
                probs = (0.7 * p_rgb + 0.3 * p_skel)[0].cpu().numpy()
                used_model = "late_fusion"
            elif model_type in ("stgcn_v2", "spatial_dg"):
                if (
                    self.stgcn_v2_model is None
                    and not self.temporal_tcn_models
                    and not self.uniform_pose_tcn_models
                ):
                    raise FileNotFoundError("AnatomicalSTGCN_v2 checkpoint is not loaded.")
                raw_kp = (
                    np.asarray(pose_keypoints, dtype=np.float32)
                    if pose_keypoints is not None
                    else self._frames_to_skel_tensor(
                        pose_frames_rgb,
                        preserve_sequence=bool(self.uniform_pose_tcn_models),
                    ).squeeze(0).cpu().numpy()
                )
                if reject_no_hands and not self._has_detected_hands(raw_kp):
                    return self._no_match_result("pose_recognizer", t0)
                if self.uniform_pose_tcn_models:
                    enriched = uniform_normalize(
                        raw_kp,
                        seq_len=self.pose_seq_len,
                        repair_hand_visibility=self.uniform_pose_hand_visibility_repaired,
                    )
                    skel_in = torch.from_numpy(enriched).unsqueeze(0).to(self.device)
                    preprocessing_done = time.perf_counter()
                    logits = torch.stack(
                        [model(skel_in) for model in self.uniform_pose_tcn_models]
                    ).mean(0)
                    assert rgb_tensor is not None
                    p_rgb = F.softmax(self.rgb_model(rgb_tensor), dim=1)
                    p_pose = F.softmax(logits, dim=1)
                    probs = (
                        UNIFORM_RGB_WEIGHT * p_rgb + UNIFORM_POSE_WEIGHT * p_pose
                    )[0].cpu().numpy()
                    used_model = "uniform_pose_rgb_ensemble"
                else:
                    if self.temporal_tcn_models or self.stgcn_ensemble_models or self.skeleton_checkpoint == STGCN_SPATIAL_CKPT_PATH:
                        enriched = augment_and_normalize(
                            raw_kp,
                            seq_len=self.pose_seq_len,
                            is_train=False,
                            aug_mode="none",
                            repair_hand_visibility=self.stgcn_hand_visibility_repaired,
                        )
                    else:
                        enriched = normalize_and_enrich_skeleton(
                            raw_kp, seq_len=self.pose_seq_len, is_train=False
                        )
                    skel_in = torch.from_numpy(enriched).unsqueeze(0).to(self.device)
                    preprocessing_done = time.perf_counter()
                    if self.temporal_tcn_models:
                        logits = torch.stack([model(skel_in) for model in self.temporal_tcn_models]).mean(0)
                        assert rgb_tensor is not None
                        p_rgb = F.softmax(self.rgb_model(rgb_tensor), dim=1)
                        p_tcn = F.softmax(logits, dim=1)
                        probs = (RGB_TCN_WEIGHT * p_rgb + (1.0 - RGB_TCN_WEIGHT) * p_tcn)[0].cpu().numpy()
                        used_model = "rgb_pose_tcn_ensemble"
                    else:
                        models = self.stgcn_ensemble_models or [self.stgcn_v2_model]
                        logits = torch.stack([model(skel_in) for model in models]).mean(0)
                        if self.stgcn_ensemble_models:
                            assert rgb_tensor is not None
                            p_rgb = F.softmax(self.rgb_model(rgb_tensor), dim=1)
                            p_skel = F.softmax(logits, dim=1)
                            probs = (RGB_ENSEMBLE_WEIGHT * p_rgb + (1.0 - RGB_ENSEMBLE_WEIGHT) * p_skel)[0].cpu().numpy()
                            used_model = "rgb_stgcn_ensemble"
                        else:
                            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
                            used_model = "spatial_dg" if self.skeleton_checkpoint == STGCN_SPATIAL_CKPT_PATH else "stgcn_v2"
            elif model_type == "fusion":
                if self.fusion_model is None:
                    raise FileNotFoundError("Fusion checkpoint is not loaded.")
                assert rgb_tensor is not None
                skel_tensor = (
                    torch.from_numpy(np.asarray(pose_keypoints, dtype=np.float32))
                    .unsqueeze(0)
                    .to(self.device)
                    if pose_keypoints is not None
                    else self._frames_to_skel_tensor(pose_frames_rgb)
                )
                if reject_no_hands and not self._has_detected_hands(skel_tensor.squeeze(0).cpu().numpy()):
                    return self._no_match_result("fusion", t0)
                preprocessing_done = time.perf_counter()
                logits = self.fusion_model(rgb_tensor, skel_tensor)
                probs = F.softmax(logits, dim=1)[0].cpu().numpy()
                used_model = "fusion"
            else:
                preprocessing_done = time.perf_counter()
                assert rgb_tensor is not None
                logits = self.rgb_model(rgb_tensor)
                probs = F.softmax(logits, dim=1)[0].cpu().numpy()

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        finished = time.perf_counter()
        if allowed_glosses:
            allowed_indices = [
                self.class_to_idx[g.strip().lower()]
                for g in allowed_glosses
                if isinstance(g, str) and g.strip().lower() in self.class_to_idx
            ]
            if allowed_indices:
                mask = np.zeros_like(probs)
                mask[allowed_indices] = 1.0
                masked = probs * mask
                if masked.sum() > 0:
                    probs = masked / masked.sum()
        raw_probs = probs.copy()
        calibration = self.confidence_calibration.get(
            used_model,
            {"temperature": 1.0, "threshold": CONFIDENCE_THRESHOLD},
        )
        temperature = float(calibration["temperature"])
        log_probs = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
        log_probs -= log_probs.max()
        probs = np.exp(log_probs)
        probs /= probs.sum()
        top5_idx = probs.argsort()[-5:][::-1]
        top1_idx = int(top5_idx[0])
        top1_conf = round(float(probs[top1_idx]), 4)
        raw_top1_conf = round(float(raw_probs[top1_idx]), 4)
        top1_gloss = self.idx_to_class[top1_idx]
        top5 = [
            {"gloss": self.idx_to_class[int(i)], "confidence": round(float(probs[i]), 4)}
            for i in top5_idx
        ]
        trans = self.grammar.transform_detailed([top1_gloss])
        latency_ms = round((finished - t0) * 1000.0, 2)
        result = {
            "status": "recognized" if top1_conf >= float(calibration["threshold"]) else "uncertain",
            "gloss": top1_gloss,
            "confidence": top1_conf,
            "raw_confidence": raw_top1_conf,
            "calibration_temperature": temperature,
            "abstention_threshold": float(calibration["threshold"]),
            "vietnamese": trans["text"],
            "top3": top5[:3],
            "top5": top5,
            "latency_ms": latency_ms,
            "preprocessing_latency_ms": round((preprocessing_done - t0) * 1000.0, 2),
            "model_inference_latency_ms": round((finished - preprocessing_done) * 1000.0, 2),
            "model_used": used_model,
        }
        if include_scores:
            result["class_probabilities"] = probs.astype(float).tolist()
            result["raw_class_probabilities"] = raw_probs.astype(float).tolist()
        return result

    def predict_video_file(self, video_path: str, model_type: str = "tuned_fusion") -> Dict:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            capture.release()
            raise ValueError("Video không hợp lệ hoặc không thể mở.")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        capture.release()
        if frame_count < MIN_WEBCAM_FRAMES:
            return {
                "status": "too_short",
                "message": f"Video cần ít nhất {MIN_WEBCAM_FRAMES} khung hình hợp lệ.",
                "frames_received": frame_count,
            }
        frames = sample_video_frames(video_path, num_frames=self.num_frames, frame_size=self.frame_size, is_train=False)
        if frames is None or len(frames) == 0 or np.all(frames == 0):
            raise ValueError("Video không hợp lệ hoặc không thể đọc khung hình.")
        uses_landmarks = model_type in (
            "late_fusion", "stgcn_v2", "spatial_dg", "fusion", "pose", "tuned_fusion"
        )
        if not uses_landmarks:
            return self.predict_from_rgb_frames(frames, model_type=model_type)
        pose_frames = self._sample_pose_video_frames(video_path)
        self._reset_holistic()
        try:
            return self.predict_from_rgb_frames(
                frames, model_type=model_type, pose_frames_rgb=pose_frames
            )
        finally:
            self._reset_holistic()

    def decode_continuous_file(self, video_path: str, window_size: int = 16, stride: int = 8) -> Dict:
        t0 = time.time()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Không thể mở tệp video.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            rgb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (self.frame_size, self.frame_size))
            frames.append(rgb)
        cap.release()
        if len(frames) < 4:
            raise ValueError("Video quá ngắn hoặc không có khung hình hợp lệ.")
        while len(frames) < window_size:
            frames.append(frames[-1])

        segments = []
        last_gloss = None
        for start in range(0, len(frames) - window_size + 1, stride):
            win = np.stack(frames[start:start + window_size])
            pred = self.predict_from_rgb_frames(win, model_type="spatial_dg")
            if pred["confidence"] >= 0.15 and pred["gloss"] != last_gloss:
                segments.append({
                    "gloss": pred["gloss"],
                    "confidence": pred["confidence"],
                    "start_sec": round(start / fps, 2),
                    "end_sec": round((start + window_size) / fps, 2),
                })
                last_gloss = pred["gloss"]

        gloss_seq = [s["gloss"] for s in segments]
        if not gloss_seq:
            # Fallback to single-clip prediction on whole video
            single = self.predict_video_file(video_path, model_type="spatial_dg")
            gloss_seq = [single["gloss"]]
            segments = [{"gloss": single["gloss"], "confidence": single["confidence"], "start_sec": 0.0, "end_sec": round(len(frames) / fps, 2)}]

        trans = self.grammar.transform_detailed(gloss_seq)
        return {
            "status": "recognized",
            "detected_segments": segments,
            "decoded_gloss_sequence": gloss_seq,
            "vietnamese": trans["text"],
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
            "model_used": "spatial_dg",
        }

    def match_text_to_glosses(
        self, text: str
    ) -> Tuple[List[str], List[str], List[Dict[str, str]]]:
        """Convert Vietnamese input into locally renderable glosses."""
        converted = self._convert_text_to_gloss(text)
        return (
            converted["gloss_sequence"],
            converted["unmatched_tokens"],
            converted["aliases_applied"],
        )

    def _convert_text_to_gloss(self, text: str) -> Dict:
        gloss_media = getattr(self, "gloss_media", {})
        converter = getattr(self, "_sentence_converter", None)
        if (
            converter is None
            or set(converter.available.values()) != set(gloss_media)
        ):
            lexicon = getattr(getattr(self, "grammar", None), "lexicon", {})
            converter = VietnameseToGlossConverter(
                lexicon,
                gloss_media,
                TEXT_GLOSS_ALIASES,
            )
            self._sentence_converter = converter
        return converter.convert(text)

    def render_text_to_video(self, text: str, mode: str = "avatar") -> Dict:
        if mode not in ("video", "avatar"):
            raise ValueError(f"Unsupported Text-to-Sign mode: {mode}")
        conversion = self._convert_text_to_gloss(text)
        matched = conversion["gloss_sequence"]
        unmatched = conversion["unmatched_tokens"]
        aliases_applied = conversion["aliases_applied"]
        applied_rules = conversion["applied_rules"]
        sources = {
            gloss: self.gloss_media[gloss].get("source", "VieSign-10K")
            for gloss in matched
        }
        if not matched:
            return {
                "status": "no_match",
                "matched_glosses": [],
                "gloss_sequence": [],
                "rendered_glosses": [],
                "failed_glosses": [],
                "missing_avatar_glosses": [],
                "unmatched_tokens": unmatched,
                "unrecognized_tokens": conversion["unrecognized_tokens"],
                "aliases_applied": aliases_applied,
                "applied_rules": applied_rules,
                "source": {},
                "video_url": None,
                "mode": mode,
                "limitation_note": (
                    f"Không có từ/cụm từ nào khớp với {len(self.gloss_media)} gloss có video "
                    "trong manifest Text-to-Sign hiện tại. Từ/cụm chưa có clip được liệt kê "
                    "trong unmatched_tokens."
                ),
            }

        rendered_glosses = matched
        missing_avatar_glosses = []
        avatar_fallback_glosses = []
        if mode == "avatar":
            rendered_glosses = [
                gloss
                for gloss in matched
                if self.gloss_media[gloss].get("skeleton_path")
                and Path(self.gloss_media[gloss]["skeleton_path"]).is_file()
            ]
            missing_avatar_glosses = [
                gloss for gloss in matched if gloss not in rendered_glosses
            ]
            if missing_avatar_glosses and all(
                Path(self.gloss_media[gloss].get("video_path", "")).is_file()
                for gloss in matched
            ):
                avatar_fallback_glosses = missing_avatar_glosses
                rendered_glosses = matched
                mode = "video"
            if not rendered_glosses:
                return {
                    "status": "no_match",
                    "matched_glosses": matched,
                    "gloss_sequence": matched,
                    "rendered_glosses": [],
                    "failed_glosses": missing_avatar_glosses,
                    "missing_avatar_glosses": missing_avatar_glosses,
                    "unmatched_tokens": unmatched,
                    "unrecognized_tokens": conversion["unrecognized_tokens"],
                    "aliases_applied": aliases_applied,
                    "applied_rules": applied_rules,
                    "source": sources,
                    "video_url": None,
                    "mode": mode,
                    "limitation_note": (
                        "Có gloss khớp, nhưng chưa có pose/keypoint cục bộ để tạo avatar."
                    ),
                }

        out_name = f"t2v_{mode}_{uuid.uuid4().hex[:10]}.mp4"
        out_path = STATIC_OUT_DIR / out_name
        failed_glosses = []

        try:
            if mode == "avatar":
                self._render_skeleton_avatar_mp4(rendered_glosses, out_path)
            else:
                rendered_glosses, failed_glosses = self._concat_real_clips_mp4(
                    rendered_glosses, out_path
                )
        except Exception:
            failed_glosses = list(rendered_glosses)
            rendered_glosses = []
            out_path.unlink(missing_ok=True)

        notes = []
        if unmatched:
            notes.append(
                f"Chưa có gloss/video trong manifest cho từ/cụm: {', '.join(unmatched)}."
            )
        if aliases_applied:
            notes.append(
                "Ánh xạ gần đúng: "
                + ", ".join(
                    f"“{item['input']}” → “{item['gloss']}”"
                    for item in aliases_applied
                )
                + "."
            )
        if missing_avatar_glosses:
            if avatar_fallback_glosses:
                notes.append(
                    "Thiếu pose cho avatar ở: "
                    f"{', '.join(avatar_fallback_glosses)}; đã chuyển toàn bộ câu sang video mẫu."
                )
            else:
                notes.append(
                    f"Thiếu pose để vẽ avatar cho: {', '.join(missing_avatar_glosses)}."
                )
        if failed_glosses:
            notes.append(
                f"Không render được clip cho: {', '.join(failed_glosses)}."
            )
        if mode == "avatar":
            notes.append(
                "Đây là avatar 2D chuyển động từ keypoint có sẵn, không phải mô hình sinh ngôn ngữ ký hiệu."
            )
        note = " ".join(notes) if notes else None
        if unmatched and not missing_avatar_glosses:
            note += (
                f" Đã render {len(rendered_glosses)} gloss "
                f"({', '.join(rendered_glosses)})."
            )
        elif missing_avatar_glosses and rendered_glosses:
            note += (
                f" Đã render {len(rendered_glosses)} gloss "
                f"({', '.join(rendered_glosses)})."
            )
        return {
            "status": "partial" if unmatched or failed_glosses or (missing_avatar_glosses and not avatar_fallback_glosses) else "ok",
            "matched_glosses": matched,
            "gloss_sequence": matched,
            "rendered_glosses": rendered_glosses,
            "failed_glosses": failed_glosses,
            "missing_avatar_glosses": missing_avatar_glosses,
            "unmatched_tokens": unmatched,
            "unrecognized_tokens": conversion["unrecognized_tokens"],
            "aliases_applied": aliases_applied,
            "applied_rules": applied_rules,
            "source": sources,
            "video_url": f"/static/{out_name}" if rendered_glosses else None,
            "mode": mode,
            "limitation_note": note,
        }

    def _concat_real_clips_mp4(
        self, glosses: List[str], out_path: Path
    ) -> Tuple[List[str], List[str]]:
        temp_segments = []
        rendered_glosses = []
        failed_glosses = []
        list_file = None
        try:
            for g in glosses:
                src = self.gloss_media.get(g, {}).get("video_path", "")
                if not src or not Path(src).is_file():
                    failed_glosses.append(g)
                    continue
                seg = Path(tempfile.gettempdir()) / f"seg_{uuid.uuid4().hex[:8]}.mp4"
                cmd = [
                    "ffmpeg", "-y", "-i", src,
                    "-vf", "scale=480:480:force_original_aspect_ratio=decrease,pad=480:480:(ow-iw)/2:(oh-ih)/2,fps=25",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an",
                    str(seg),
                ]
                try:
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception:
                    failed_glosses.append(g)
                    seg.unlink(missing_ok=True)
                    continue
                temp_segments.append(seg)
                rendered_glosses.append(g)

            if not temp_segments:
                return [], failed_glosses

            list_file = Path(tempfile.gettempdir()) / f"concat_{uuid.uuid4().hex[:8]}.txt"
            list_file.write_text("\n".join(f"file '{s}'" for s in temp_segments), encoding="utf-8")
            cmd_concat = [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", str(list_file), "-c", "copy", str(out_path),
            ]
            subprocess.run(cmd_concat, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return rendered_glosses, failed_glosses
        except Exception:
            out_path.unlink(missing_ok=True)
            return [], list(dict.fromkeys([*failed_glosses, *rendered_glosses]))
        finally:
            if list_file is not None:
                list_file.unlink(missing_ok=True)
            for s in temp_segments:
                s.unlink(missing_ok=True)

    def _render_skeleton_avatar_mp4(self, glosses: List[str], out_path: Path) -> None:
        raw_video = Path(tempfile.gettempdir()) / f"avatar_{uuid.uuid4().hex[:8]}.mp4"
        w, h = 640, 480
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_video), fourcc, 15.0, (w, h))
        if not writer.isOpened():
            raise RuntimeError("Could not initialize the avatar video writer.")
        frames_written = 0
        try:
            for gloss_index, g in enumerate(glosses, start=1):
                s_path = self.gloss_media[g].get("skeleton_path", "")
                if not s_path or not Path(s_path).is_file():
                    raise FileNotFoundError(f"Pose/keypoint file is unavailable for gloss '{g}'.")
                with np.load(s_path) as skeleton:
                    kp_seq = np.asarray(skeleton["keypoints"], dtype=np.float32)
                if kp_seq.ndim != 3 or kp_seq.shape[1:] != (75, 3) or len(kp_seq) == 0:
                    raise ValueError(f"Invalid keypoint sequence for gloss '{g}'.")

                finite_xy = np.isfinite(kp_seq[:, :, :2]).all(axis=2)
                body_valid = finite_xy[:, :33] & (kp_seq[:, :33, 2] > 0.1)
                hand_valid = finite_xy[:, 33:] & np.any(
                    np.abs(kp_seq[:, 33:, :2]) > 1e-6, axis=2
                )
                valid_xy = np.concatenate([body_valid, hand_valid], axis=1)
                if not np.any(valid_xy):
                    raise ValueError(f"No visible keypoints are available for gloss '{g}'.")
                coords = kp_seq[:, :, :2][valid_xy].copy()
                coords[:, 0] *= w
                coords[:, 1] *= h
                low = coords.min(axis=0)
                high = coords.max(axis=0)
                span = np.maximum(high - low, 1.0)
                scale = min((w - 100) / span[0], (h - 110) / span[1])
                offset = np.array(
                    [(w - span[0] * scale) / 2, (h - span[1] * scale) / 2 + 24],
                    dtype=np.float32,
                ) - low * scale

                for frame_kp in kp_seq:
                    canvas = np.full((h, w, 3), (18, 24, 38), dtype=np.uint8)
                    for y in range(70, h, 48):
                        cv2.line(canvas, (24, y), (w - 24, y), (28, 38, 52), 1)

                    mapped = np.rint(
                        np.nan_to_num(frame_kp[:, :2], nan=0.0)
                        * np.array([w, h], dtype=np.float32)
                        * scale
                        + offset
                    ).astype(np.int32)
                    confidence = np.nan_to_num(frame_kp[:, 2], nan=0.0)

                    if all(confidence[i] > 0.1 for i in (11, 12, 23, 24)):
                        torso = mapped[[11, 12, 24, 23]].reshape((-1, 1, 2))
                        overlay = canvas.copy()
                        cv2.fillConvexPoly(overlay, torso, (76, 82, 130), cv2.LINE_AA)
                        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)

                    for a, b in POSE_EDGES:
                        if confidence[a] > 0.1 and confidence[b] > 0.1:
                            p1 = tuple(mapped[a])
                            p2 = tuple(mapped[b])
                            cv2.line(canvas, p1, p2, (38, 46, 70), 10, cv2.LINE_AA)
                            cv2.line(canvas, p1, p2, (100, 190, 255), 6, cv2.LINE_AA)

                    if confidence[0] > 0.1 and confidence[11] > 0.1 and confidence[12] > 0.1:
                        nose = mapped[0]
                        shoulder_width = float(np.linalg.norm(mapped[11] - mapped[12]))
                        radius = max(15, min(32, int(shoulder_width * 0.27)))
                        center = (int(nose[0]), int(nose[1] - radius * 0.35))
                        cv2.circle(canvas, center, radius + 3, (20, 27, 38), -1, cv2.LINE_AA)
                        cv2.circle(canvas, center, radius, (196, 174, 148), -1, cv2.LINE_AA)
                        cv2.circle(
                            canvas,
                            (center[0] - radius // 3, center[1] - radius // 5),
                            max(2, radius // 12),
                            (30, 38, 48),
                            -1,
                            cv2.LINE_AA,
                        )
                        cv2.circle(
                            canvas,
                            (center[0] + radius // 3, center[1] - radius // 5),
                            max(2, radius // 12),
                            (30, 38, 48),
                            -1,
                            cv2.LINE_AA,
                        )

                    for wrist, hand in ((15, 33), (16, 54)):
                        if confidence[wrist] > 0.1 and np.any(np.abs(frame_kp[hand, :2]) > 1e-6):
                            cv2.line(
                                canvas, tuple(mapped[wrist]), tuple(mapped[hand]),
                                (100, 190, 255), 5, cv2.LINE_AA,
                            )

                    for offset, color in [(33, (80, 230, 160)), (54, (255, 160, 80))]:
                        for a, b in HAND_EDGES:
                            pa, pb = frame_kp[offset + a], frame_kp[offset + b]
                            if (
                                np.isfinite(pa[:2]).all()
                                and np.isfinite(pb[:2]).all()
                                and np.any(np.abs(pa[:2]) > 1e-6)
                                and np.any(np.abs(pb[:2]) > 1e-6)
                            ):
                                p1, p2 = tuple(mapped[offset + a]), tuple(mapped[offset + b])
                                cv2.line(canvas, p1, p2, color, 3, cv2.LINE_AA)
                                cv2.circle(canvas, p1, 4, (244, 246, 255), -1, cv2.LINE_AA)
                    cv2.putText(
                        canvas, f"AVATAR 2D  |  {gloss_index}/{len(glosses)}  |  {g.upper()}",
                        (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (240, 240, 240), 2, cv2.LINE_AA,
                    )
                    writer.write(canvas)
                    frames_written += 1
        finally:
            writer.release()

        if frames_written == 0:
            raw_video.unlink(missing_ok=True)
            raise ValueError("No avatar frames were rendered.")
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(raw_video), "-c:v", "libx264",
                    "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(out_path),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        finally:
            raw_video.unlink(missing_ok=True)


def create_app(service: Optional[VSLBackendService] = None) -> Flask:
    app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
    svc = service or VSLBackendService()
    stream_smoother = WebcamStreamSmoother(confidence_threshold=CONFIDENCE_THRESHOLD)
    stream_pose_cache = (
        WebcamPoseSessionCache(
            svc._create_realtime_holistic,
            svc._extract_keypoints,
            svc._close_holistic_tracker,
        )
        if isinstance(svc, VSLBackendService)
        else None
    )

    def decode_webcam_frames(raw_frames: object, max_frames: int = 64) -> np.ndarray:
        if not isinstance(raw_frames, list) or not raw_frames:
            raise ValueError("Không có frame webcam hợp lệ.")
        if len(raw_frames) > max_frames:
            raise ValueError(f"Mỗi yêu cầu chỉ nhận tối đa {max_frames} frame.")
        decoded = []
        for item in raw_frames:
            if not isinstance(item, str):
                raise ValueError("Frame webcam phải là chuỗi base64 hợp lệ.")
            if "," in item:
                item = item.split(",", 1)[1]
            try:
                frame_bytes = base64.b64decode(item, validate=True)
            except (base64.binascii.Error, ValueError) as exc:
                raise ValueError("Frame webcam không phải base64 hợp lệ.") from exc
            image = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Không thể giải mã khung hình từ webcam.")
            decoded.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return np.stack(decoded)

    @app.after_request
    def add_cors(resp):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return resp

    @app.route("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.route("/api/v1/health", methods=["GET"])
    def health():
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        gpu_mem = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
        local_cam = False
        try:
            cap = cv2.VideoCapture(0)
            local_cam = cap.isOpened()
            cap.release()
        except Exception:
            local_cam = False
        if (
            svc.uniform_pose_tcn_models
            and svc.stgcn_v2_model is not None
            and svc.stgcn_checkpoint is not None
        ):
            default_recognizer = "validation_tuned_fusion"
            skeleton_checkpoints = [
                svc.stgcn_checkpoint.name,
                *(path.name for path in UNIFORM_POSE_TCN_CKPT_PATHS),
            ]
        elif svc.uniform_pose_tcn_models:
            default_recognizer = "uniform_pose_rgb_ensemble"
            skeleton_checkpoints = [
                path.name for path in UNIFORM_POSE_TCN_CKPT_PATHS
            ]
        elif svc.temporal_tcn_models:
            default_recognizer = "rgb_pose_tcn_ensemble"
            skeleton_checkpoints = [str(path.name) for path in TCN_ENSEMBLE_CKPT_PATHS]
        elif svc.stgcn_ensemble_models:
            default_recognizer = "rgb_stgcn_ensemble"
            skeleton_checkpoints = [str(path.name) for path in STGCN_ENSEMBLE_CKPT_PATHS]
        else:
            default_recognizer = "spatial_dg"
            skeleton_checkpoints = [str(svc.skeleton_checkpoint.name)]
        loaded_models = ["rgb", default_recognizer]
        if svc.stgcn_v2_model is not None:
            loaded_models.append("spatial_dg")
        if svc.uniform_pose_tcn_models:
            loaded_models.append("pose")
            loaded_models.append("uniform_pose_rgb_ensemble")
        if svc.fusion_model is not None:
            loaded_models.append("fusion")
        return jsonify({
            "status": "ok",
            "device": str(svc.device),
            "gpu_name": gpu_name,
            "gpu_memory_allocated_mb": gpu_mem,
            "gpu_peak_memory_allocated_mb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0,
            "num_classes": svc.num_classes,
            "loaded_models": loaded_models,
            "default_recognizer": default_recognizer,
            "webcam_recognizer": default_recognizer,
            "skeleton_checkpoint": str(
                svc.stgcn_checkpoint.name
                if svc.stgcn_checkpoint is not None
                else svc.skeleton_checkpoint.name
            ),
            "skeleton_checkpoints": skeleton_checkpoints,
            "mediapipe_version": mp.__version__,
            "pose_input_frames": svc.pose_seq_len,
            "rgb_input_frames": svc.num_frames,
            "pose_landmark_order": "pose[0:33], left_hand[33:54], right_hand[54:75]",
            "t2v_gloss_count": len(svc.gloss_media),
            "local_webcam_available": local_cam,
        })

    @app.route("/api/v1/labels", methods=["GET"])
    def labels():
        all_labels = sorted(svc.class_to_idx.keys())
        t2v_labels = sorted(svc.gloss_media.keys())
        return jsonify({
            "status": "ok",
            "count": len(all_labels),
            "labels": all_labels,
            "t2v_available_count": len(t2v_labels),
            "t2v_labels": t2v_labels,
        })

    def _extract_upload_bytes() -> bytes:
        if "file" in request.files:
            return request.files["file"].read()
        if "video" in request.files:
            return request.files["video"].read()
        return request.get_data()

    @app.route("/api/v1/recognize-clip", methods=["POST", "OPTIONS"])
    def recognize_clip():
        if request.method == "OPTIONS":
            return ("", 204)
        video_bytes = _extract_upload_bytes()
        if not video_bytes:
            return jsonify({"status": "error", "error_code": "EMPTY_BODY", "message": "Không nhận được dữ liệu video."}), 400
        model_type = request.args.get("model", "tuned_fusion")
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name
        try:
            res = svc.predict_video_file(tmp_path, model_type=model_type)
            return jsonify(res)
        except ValueError as e:
            return jsonify({"status": "error", "error_code": "INVALID_VIDEO", "message": str(e)}), 400
        except FileNotFoundError as e:
            return jsonify({"status": "error", "error_code": "MODEL_NOT_FOUND", "message": str(e)}), 404
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    @app.route("/api/v1/decode-stream", methods=["POST", "OPTIONS"])
    def decode_stream():
        if request.method == "OPTIONS":
            return ("", 204)
        video_bytes = _extract_upload_bytes()
        if not video_bytes:
            return jsonify({"status": "error", "error_code": "EMPTY_BODY", "message": "Không nhận được dữ liệu video."}), 400
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name
        try:
            res = svc.decode_continuous_file(tmp_path)
            return jsonify(res)
        except ValueError as e:
            return jsonify({"status": "error", "error_code": "INVALID_VIDEO", "message": str(e)}), 400
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    @app.route("/api/v1/translate-gloss-sequence", methods=["POST", "OPTIONS"])
    def translate_gloss_sequence():
        if request.method == "OPTIONS":
            return ("", 204)
        data = request.get_json(silent=True) or {}
        glosses = data.get("glosses")
        if (
            not isinstance(glosses, list)
            or len(glosses) > 2048
            or any(not isinstance(gloss, str) or len(gloss) > 128 for gloss in glosses)
        ):
            return jsonify({
                "status": "error",
                "message": "glosses phải là danh sách tối đa 2048 chuỗi hợp lệ.",
            }), 400
        gloss_sequence = [gloss.strip() for gloss in glosses if gloss.strip()]
        result = svc.grammar.transform_detailed(gloss_sequence)
        return jsonify({
            "status": "ok",
            "gloss_sequence": gloss_sequence,
            "vietnamese": result["text"],
            "applied_rules": result["applied_rules"],
        })

    @app.route("/api/v1/text-to-sign", methods=["POST", "OPTIONS"])
    def text_to_sign():
        if request.method == "OPTIONS":
            return ("", 204)
        data = request.get_json(silent=True) or {}
        text = str(data.get("text", "")).strip()
        mode = str(data.get("mode", "avatar")).strip().lower()
        if mode not in ("video", "avatar"):
            mode = "avatar"
        if not text:
            return jsonify({"status": "error", "message": "Vui lòng nhập văn bản tiếng Việt."}), 400
        try:
            res = svc.render_text_to_video(text, mode=mode)
            return jsonify(res)
        except Exception as e:
            return jsonify({"status": "error", "message": f"Lỗi tạo video: {e}"}), 500

    @app.route("/api/v1/webcam/predict-frames", methods=["POST", "OPTIONS"])
    def webcam_predict_frames():
        if request.method == "OPTIONS":
            return ("", 204)
        data = request.get_json(silent=True) or {}
        model_type = str(data.get("model", "tuned_fusion"))
        reset_pose_tracker = bool(data.get("reset_pose_tracker", True))
        if reset_pose_tracker:
            svc._reset_holistic()
        try:
            frames_rgb = decode_webcam_frames(data.get("frames"))
            if len(frames_rgb) < MIN_WEBCAM_FRAMES:
                return jsonify({
                    "status": "too_short",
                    "frames_received": len(frames_rgb),
                    "minimum_frames": MIN_WEBCAM_FRAMES,
                })
            raw_pose_frames = data.get("pose_frames")
            pose_frames_rgb = (
                decode_webcam_frames(raw_pose_frames, max_frames=256)
                if raw_pose_frames is not None
                else sample_webcam_pose_frames(frames_rgb)
            )
            if len(pose_frames_rgb) < MIN_WEBCAM_FRAMES:
                return jsonify({
                    "status": "too_short",
                    "pose_frames_received": len(pose_frames_rgb),
                    "minimum_frames": MIN_WEBCAM_FRAMES,
                })
            requested_models = data.get("models")
            if requested_models is not None:
                supported_models = {
                    "rgb", "pose", "spatial_dg", "stgcn_v2", "late_fusion",
                    "tuned_fusion", "fusion"
                }
                if (
                    not isinstance(requested_models, list)
                    or not requested_models
                    or any(not isinstance(model, str) for model in requested_models)
                ):
                    raise ValueError("models must be a non-empty list of model names.")
                models = list(dict.fromkeys(requested_models))
                unsupported = set(models) - supported_models
                if unsupported:
                    raise ValueError(
                        f"Unsupported models: {', '.join(sorted(unsupported))}."
                    )

                pose_models = set(models) - {"rgb"}
                shared_pose_keypoints = None
                pose_extraction_ms = 0.0
                if pose_models:
                    if not isinstance(svc, VSLBackendService):
                        raise ValueError("Shared pose extraction is unavailable.")
                    pose_started = time.perf_counter()
                    shared_pose_keypoints = svc._frames_to_skel_tensor(
                        pose_frames_rgb,
                        preserve_sequence=bool(svc.uniform_pose_tcn_models),
                    ).squeeze(0).cpu().numpy()
                    pose_extraction_ms = (
                        time.perf_counter() - pose_started
                    ) * 1000.0

                predictions = {}
                for requested_model in models:
                    if requested_model == "rgb":
                        prediction = svc.predict_from_rgb_frames(
                            frames_rgb,
                            model_type=requested_model,
                            include_scores=bool(data.get("include_scores", False)),
                        )
                    else:
                        prediction = svc.predict_from_rgb_frames(
                            frames_rgb,
                            model_type=requested_model,
                            include_scores=bool(data.get("include_scores", False)),
                            pose_frames_rgb=pose_frames_rgb,
                            pose_keypoints=shared_pose_keypoints,
                            reject_no_hands=True,
                        )
                        prediction["pose_extraction_latency_ms"] = round(
                            pose_extraction_ms, 2
                        )
                        prediction["preprocessing_latency_ms"] = round(
                            float(prediction["preprocessing_latency_ms"])
                            + pose_extraction_ms,
                            2,
                        )
                        prediction["latency_ms"] = round(
                            float(prediction["latency_ms"]) + pose_extraction_ms,
                            2,
                        )
                    prediction["frames_received"] = len(frames_rgb)
                    prediction["pose_frames_received"] = (
                        len(pose_frames_rgb) if requested_model != "rgb" else 0
                    )
                    predictions[requested_model] = prediction
                return jsonify({
                    "status": "ok",
                    "predictions": predictions,
                    "frames_received": len(frames_rgb),
                    "pose_frames_received": (
                        len(pose_frames_rgb) if pose_models else 0
                    ),
                    "pose_extraction_latency_ms": round(pose_extraction_ms, 2),
                })

            res = svc.predict_from_rgb_frames(
                frames_rgb,
                model_type=model_type,
                include_scores=bool(data.get("include_scores", False)),
                pose_frames_rgb=pose_frames_rgb,
                reject_no_hands=True,
                allowed_glosses=data.get("allowed_glosses"),
            )
            res["frames_received"] = len(frames_rgb)
            res["pose_frames_received"] = len(pose_frames_rgb)
            return jsonify(res)
        except FileNotFoundError as e:
            return jsonify({"status": "error", "message": str(e)}), 404
        except ValueError as e:
            return jsonify({"status": "error", "message": str(e)}), 400
        finally:
            if reset_pose_tracker:
                svc._reset_holistic()

    @app.route("/api/v1/webcam/stream", methods=["POST", "OPTIONS"])
    def webcam_stream():
        if request.method == "OPTIONS":
            return ("", 204)
        data = request.get_json(silent=True) or {}
        session_id = str(data.get("session_id", "")).strip()
        if not session_id or len(session_id) > 128:
            return jsonify({"status": "error", "message": "session_id không hợp lệ."}), 400
        try:
            frames_rgb = decode_webcam_frames(data.get("frames"))
            if len(frames_rgb) < MIN_WEBCAM_FRAMES:
                return jsonify({
                    "status": "too_short",
                    "frames_received": len(frames_rgb),
                    "minimum_frames": MIN_WEBCAM_FRAMES,
                })
            model_type = str(data.get("model", "tuned_fusion"))
            pose_keypoints = None
            pose_frames_processed = 0
            pose_extraction_ms = 0.0
            if model_type in (
                "late_fusion", "stgcn_v2", "spatial_dg", "fusion", "pose", "tuned_fusion"
            ):
                if stream_pose_cache is None:
                    raise ValueError("Streaming pose extraction is unavailable.")
                pose_frame_stride = data.get(
                    "pose_frame_stride", WEBCAM_POSE_FRAME_STRIDE
                )
                if (
                    not isinstance(pose_frame_stride, int)
                    or isinstance(pose_frame_stride, bool)
                    or not 1 <= pose_frame_stride <= 64
                ):
                    raise ValueError(
                        "pose_frame_stride must be an integer from 1 to 64."
                    )
                pose_started = time.perf_counter()
                pose_keypoints, pose_frames_processed = stream_pose_cache.update(
                    session_id,
                    sample_webcam_pose_frames(frames_rgb, pose_frame_stride),
                )
                pose_keypoints = svc._interpolate_missing_keypoints(pose_keypoints, max_gap=4)
                frames_rgb, pose_keypoints = svc._trim_active_signing_segment(
                    frames_rgb, pose_keypoints, min_frames=10
                )
                pose_extraction_ms = (time.perf_counter() - pose_started) * 1000.0
            route_started = time.perf_counter()
            if pose_keypoints is not None:
                prediction = svc.predict_from_rgb_frames(
                    frames_rgb,
                    model_type=model_type,
                    pose_keypoints=pose_keypoints,
                    reject_no_hands=True,
                    allowed_glosses=data.get("allowed_glosses"),
                )
            else:
                prediction = svc.predict_from_rgb_frames(
                    frames_rgb,
                    model_type=model_type,
                    reject_no_hands=True,
                    allowed_glosses=data.get("allowed_glosses"),
                )
            if pose_keypoints is not None:
                prediction["pose_extraction_latency_ms"] = round(pose_extraction_ms, 2)
                prediction["preprocessing_latency_ms"] = round(
                    float(prediction["preprocessing_latency_ms"]) + pose_extraction_ms,
                    2,
                )
                prediction["latency_ms"] = round(
                    (time.perf_counter() - route_started + pose_extraction_ms / 1000.0)
                    * 1000.0,
                    2,
                )
            else:
                prediction["pose_extraction_latency_ms"] = 0.0
            prediction["pose_frames_processed"] = pose_frames_processed
            if pose_keypoints is not None:
                prediction["detected_hands"] = svc._detected_hand_sides(
                    pose_keypoints
                )
            smoothing = stream_smoother.update(session_id, prediction)
            prediction["raw_gloss"] = prediction["gloss"]
            prediction.update(smoothing)
            prediction["gloss"] = smoothing["stable_gloss"] or prediction["raw_gloss"]
            prediction["frames_received"] = len(frames_rgb)
            return jsonify(prediction)
        except FileNotFoundError as e:
            return jsonify({"status": "error", "message": str(e)}), 404
        except ValueError as e:
            return jsonify({"status": "error", "message": str(e)}), 400

    @app.route("/api/v1/webcam/stream/reset", methods=["POST", "OPTIONS"])
    def webcam_stream_reset():
        if request.method == "OPTIONS":
            return ("", 204)
        data = request.get_json(silent=True) or {}
        session_id = str(data.get("session_id", "")).strip()
        if not session_id or len(session_id) > 128:
            return jsonify({"status": "error", "message": "session_id không hợp lệ."}), 400
        stream_smoother.reset(session_id)
        if stream_pose_cache is not None:
            stream_pose_cache.reset(session_id)
        return jsonify({"status": "ok"})

    @app.route("/api/v1/webcam/local-status", methods=["GET"])
    def webcam_local_status():
        cap = cv2.VideoCapture(0)
        opened = cap.isOpened()
        cap.release()
        if not opened:
            return jsonify({
                "status": "unavailable",
                "message": "Không tìm thấy thiết bị /dev/video* trên máy chủ. Hãy dùng camera trình duyệt (getUserMedia).",
            }), 404
        return jsonify({"status": "available", "device": "/dev/video0"})

    return app


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    app = create_app()
    app.run(host=args.host, port=args.port, debug=False)
