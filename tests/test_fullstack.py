"""Unit and integration tests for the Full-Stack VSL Demo."""

import base64
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.fusion.fusion import CrossModalFusionVSL
from train_sign_recognition_model import sample_video_frames
from train_skeleton_islr import load_mediapipe_npz
from backend_app import VSLBackendService, create_app


class TestVSLFullStack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = VSLBackendService()
        cls.app = create_app(cls.service)
        cls.client = cls.app.test_client()
        cls.df = pd.read_csv(ROOT / "data" / "processed" / "islr_manifest.csv")
        cls.sample_row = cls.df[cls.df["split"] == "test"].iloc[0]

    def test_01_preprocessing_shapes(self):
        v_path = str(ROOT / self.sample_row["video_path"])
        frames = sample_video_frames(v_path, num_frames=16, frame_size=224, is_train=False)
        self.assertEqual(frames.shape, (16, 224, 224, 3))

        skel_df = pd.read_csv(ROOT / "data" / "processed" / "skeleton_viesign10k" / "skeleton_viesign10k_manifest.csv")
        s_row = skel_df[skel_df["sample_id"] == self.sample_row["sample_id"]].iloc[0]
        kp = load_mediapipe_npz(ROOT / s_row["skeleton_path"], seq_len=32, is_train=False)
        self.assertEqual(kp.shape, (32, 75, 3))

    def test_02_fusion_model_forward(self):
        model = CrossModalFusionVSL(num_classes=420)
        rgb = torch.randn(2, 4, 3, 64, 64)
        skel = torch.randn(2, 32, 75, 3)
        out = model(rgb, skel)
        self.assertEqual(out.shape, (2, 420))

    def test_03_missing_checkpoint_error(self):
        with self.assertRaises(FileNotFoundError):
            VSLBackendService(rgb_ckpt_path=ROOT / "checkpoints_combined_resnet50" / "nonexistent.pt")

    def test_04_health_and_labels(self):
        r = self.client.get("/api/v1/health")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(data["num_classes"], 420)
        self.assertIn("rgb", data["loaded_models"])
        self.assertIn("validation_tuned_fusion", data["loaded_models"])
        self.assertIn("spatial_dg", data["loaded_models"])
        self.assertIn("pose", data["loaded_models"])
        self.assertIn("uniform_pose_rgb_ensemble", data["loaded_models"])
        self.assertEqual(data["default_recognizer"], "validation_tuned_fusion")
        self.assertEqual(data["webcam_recognizer"], "validation_tuned_fusion")

        r2 = self.client.get("/api/v1/labels")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.get_json()["count"], 420)
        homepage = self.client.get("/").get_data(as_text=True)
        self.assertIn('value="tuned_fusion" selected', homepage)

    def test_05_recognize_real_video_and_invalid_video(self):
        v_path = ROOT / self.sample_row["video_path"]
        with open(v_path, "rb") as f:
            r = self.client.post("/api/v1/recognize-clip", data=f.read(), content_type="video/mp4")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertIn("gloss", data)
        self.assertIn("confidence", data)
        self.assertEqual(len(data["top5"]), 5)
        self.assertEqual(data["model_used"], "validation_tuned_fusion")

        # Invalid video bytes
        r_bad = self.client.post("/api/v1/recognize-clip", data=b"not_a_video", content_type="video/mp4")
        self.assertEqual(r_bad.status_code, 400)
        self.assertEqual(r_bad.get_json()["error_code"], "INVALID_VIDEO")

        # Empty body
        r_empty = self.client.post("/api/v1/recognize-clip", data=b"")
        self.assertEqual(r_empty.status_code, 400)

    def test_06_text_to_sign_real_and_partial(self):
        r = self.client.post(
            "/api/v1/text-to-sign",
            data=json.dumps({"text": "tự tin xyz_khong_ton_tai", "mode": "video"}),
            content_type="application/json",
        )
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(data["status"], "partial")
        self.assertEqual(data["matched_glosses"], ["tự tin"])
        self.assertIn("xyz_khong_ton_tai", data["unmatched_tokens"])
        self.assertTrue(data["video_url"].startswith("/static/"))
        out_file = ROOT / "frontend" / data["video_url"].lstrip("/")
        self.assertTrue(out_file.exists())
        unmatched = self.client.post(
            "/api/v1/text-to-sign",
            data=json.dumps({"text": "gloss_khong_ton_tai", "mode": "video"}),
            content_type="application/json",
        )
        self.assertEqual(unmatched.status_code, 200)
        self.assertEqual(unmatched.get_json()["status"], "no_match")

    def test_07_webcam_frame_batch_inference(self):
        # Create 4 encoded JPEG frames from a real video
        v_path = str(ROOT / self.sample_row["video_path"])
        frames = sample_video_frames(v_path, num_frames=4, frame_size=224, is_train=False)
        b64_frames = []
        for fr in frames:
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            self.assertTrue(ok)
            b64_frames.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"))
        r = self.client.post(
            "/api/v1/webcam/predict-frames",
            data=json.dumps({"frames": b64_frames}),
            content_type="application/json",
        )
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertIn("gloss", data)
        self.assertEqual(data["frames_received"], 4)
        self.assertEqual(data["model_used"], "validation_tuned_fusion")

    def test_08_webcam_rejects_too_short_clip_and_missing_hands(self):
        v_path = str(ROOT / self.sample_row["video_path"])
        frame = sample_video_frames(v_path, num_frames=1, frame_size=224, is_train=False)[0]
        ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.assertTrue(ok)
        response = self.client.post(
            "/api/v1/webcam/predict-frames",
            data=json.dumps({
                "frames": ["data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")]
            }),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "too_short")

        no_hands = np.zeros((4, 75, 3), dtype=np.float32)
        self.assertFalse(VSLBackendService._has_detected_hands(no_hands))
        fake_tracker = SimpleNamespace(
            process=lambda frame: SimpleNamespace(
                pose_landmarks=None,
                left_hand_landmarks=SimpleNamespace(
                    landmark=[SimpleNamespace(x=0.5, y=0.5, visibility=0.0)]
                ),
                right_hand_landmarks=None,
            )
        )
        extracted = VSLBackendService._extract_keypoints(
            fake_tracker, np.zeros((2, 2, 3), dtype=np.uint8)
        )
        self.assertEqual(extracted[33, 2], 0.0)
        self.assertTrue(VSLBackendService._has_detected_hands(extracted[None, ...]))

        pose_service = object.__new__(VSLBackendService)
        pose_service.device = torch.device("cpu")
        pose_service._frames_to_rgb_tensor = lambda frames: torch.zeros(1, 4, 3, 224, 224)
        pose_service.stgcn_v2_model = object()
        pose_service.temporal_tcn_models = []
        pose_service.uniform_pose_tcn_models = []
        pose_service.stgcn_ensemble_models = []
        no_match = pose_service.predict_from_rgb_frames(
            np.zeros((4, 224, 224, 3), dtype=np.uint8),
            model_type="spatial_dg",
            pose_keypoints=no_hands,
            reject_no_hands=True,
        )
        self.assertEqual(no_match["status"], "no_match")
        pose_service.uniform_pose_tcn_models = [object()]
        tuned_no_match = pose_service.predict_from_rgb_frames(
            np.zeros((4, 224, 224, 3), dtype=np.uint8),
            model_type="tuned_fusion",
            pose_keypoints=no_hands,
            reject_no_hands=True,
        )
        self.assertEqual(tuned_no_match["status"], "no_match")
        no_hands[0, 33, 2] = 1.0
        self.assertTrue(VSLBackendService._has_detected_hands(no_hands))

    def test_09_avatar_video_is_playable(self):
        response = self.client.post(
            "/api/v1/text-to-sign",
            data=json.dumps({"text": "tự tin", "mode": "avatar"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        video_path = ROOT / "frontend" / response.get_json()["video_url"].lstrip("/")
        capture = cv2.VideoCapture(str(video_path))
        try:
            self.assertTrue(capture.isOpened())
            ok, frame = capture.read()
            self.assertTrue(ok)
            self.assertEqual(frame.shape[2], 3)
        finally:
            capture.release()


if __name__ == "__main__":
    unittest.main(verbosity=2)
