"""Unit and integration tests for the Full-Stack VSL Demo."""

import base64
import json
import tempfile
import time
import unittest
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.fusion.fusion import CrossModalFusionVSL
from scripts.training.train_sign_recognition_model import sample_video_frames
from scripts.training.train_skeleton_islr import load_mediapipe_npz
from scripts.training.train_skeleton_stgcn_dg import augment_and_normalize
from scripts.training.train_pose_temporal_uniform_v4 import uniform_normalize
from src.preprocessing.hand_keypoint_preprocessing import repair_hand_keypoints
from backend_app import (
    VSLBackendService,
    create_app,
    normalize_gloss_lookup_text,
    sample_webcam_pose_frames,
)


class TestVSLFullStack(unittest.TestCase):
    def test_text_to_gloss_normalizes_unicode_for_chu_re(self):
        decomposed = unicodedata.normalize("NFD", "chú rể")
        self.assertEqual(normalize_gloss_lookup_text(decomposed), "chú rể")
        matched, unmatched, aliases = self.service.match_text_to_glosses(
            "  CHÚ   RỂ! "
        )
        self.assertEqual(matched, ["chú rể"])
        self.assertEqual(unmatched, [])
        self.assertEqual(aliases, [])

    def test_webcam_pose_sampling_matches_training_stride(self):
        frames = np.arange(20, dtype=np.uint8).reshape(20, 1, 1, 1)

        sampled = sample_webcam_pose_frames(frames)
        short = sample_webcam_pose_frames(frames[:4])

        np.testing.assert_array_equal(
            sampled[:, 0, 0, 0], np.arange(0, 20, 4)
        )
        np.testing.assert_array_equal(short, frames[:4])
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

    def test_detected_hand_visibility_is_repaired_and_short_gaps_interpolated(self):
        keypoints = np.zeros((5, 75, 3), dtype=np.float32)
        landmarks = np.arange(21, dtype=np.float32)
        for frame, x_shift in ((0, 0.0), (2, 0.2)):
            keypoints[frame, 33:54, 0] = 0.3 + landmarks * 0.001 + x_shift
            keypoints[frame, 33:54, 1] = 0.4 + landmarks * 0.001

        repaired = repair_hand_keypoints(keypoints)
        self.assertTrue(np.all(repaired[[0, 1, 2], 33:54, 2] == 1.0))
        self.assertTrue(
            np.allclose(
                repaired[1, 33:54, 0],
                (repaired[0, 33:54, 0] + repaired[2, 33:54, 0]) / 2,
            )
        )
        self.assertTrue(np.all(repaired[:, 54:75, 2] == 0.0))

        pose_features = uniform_normalize(
            keypoints, seq_len=5, repair_hand_visibility=True
        )
        stgcn_features = augment_and_normalize(
            keypoints,
            seq_len=5,
            is_train=False,
            repair_hand_visibility=True,
        )
        self.assertTrue(np.any(np.abs(pose_features[:, 33:54, :2]) > 1e-6))
        self.assertTrue(np.any(np.abs(stgcn_features[:, 33:54, :2]) > 1e-6))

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
        self.assertIn(
            "stgcn_dg_handfix_spatial_seed42_best.pt",
            data["skeleton_checkpoints"],
        )
        self.assertTrue(self.service.stgcn_hand_visibility_repaired)
        self.assertTrue(self.service.uniform_pose_hand_visibility_repaired)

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
        matched, unmatched, aliases = self.service.match_text_to_glosses(
            "tôi yêu dseb65b"
        )
        self.assertEqual(matched, ["thương yêu"])
        self.assertEqual(unmatched, ["tôi", "dseb65b"])
        self.assertEqual(
            aliases,
            [{"input": "yêu", "gloss": "thương yêu"}],
        )
        phrase_response = self.client.post(
            "/api/v1/text-to-sign",
            data=json.dumps({"text": "tôi yêu dseb65b"}),
            content_type="application/json",
        )
        self.assertEqual(phrase_response.status_code, 200)
        phrase_data = phrase_response.get_json()
        self.assertEqual(phrase_data["mode"], "avatar")
        self.assertEqual(phrase_data["status"], "partial")
        self.assertEqual(phrase_data["rendered_glosses"], ["thương yêu"])
        self.assertEqual(phrase_data["unmatched_tokens"], ["tôi", "dseb65b"])
        self.assertTrue(phrase_data["video_url"])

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

    def test_text_to_sign_returns_rule_based_gloss_order(self):
        response = self.client.post(
            "/api/v1/text-to-sign",
            data=json.dumps({
                "text": "em trai thường xuyên học giỏi",
                "mode": "video",
            }),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(
            data["gloss_sequence"],
            ["em trai", "học giỏi", "thường xuyên"],
        )
        self.assertEqual(
            [rule["rule_id"] for rule in data["applied_rules"]],
            ["R_S2G_FREQUENCY"],
        )
        self.assertEqual(data["unmatched_tokens"], [])

    def test_text_to_sign_expanded_manifest_reports_sources_and_latency(self):
        cases = [
            ("mẹ hát", ["mẹ", "hát"]),
            ("hôm nay mẹ hát", ["hôm nay", "mẹ", "hát"]),
            ("chị xem ti-vi", ["chị", "xem", "ti-vi"]),
            ("em không hiểu", ["em", "không hiểu"]),
            ("địa chỉ", ["địa chỉ"]),
            ("tiếp tân", ["tiếp tân"]),
            ("tỉnh", ["tỉnh"]),
        ]
        for text, expected_glosses in cases:
            started = time.perf_counter()
            response = self.client.post(
                "/api/v1/text-to-sign",
                data=json.dumps({"text": text, "mode": "video"}),
                content_type="application/json",
            )
            elapsed = time.perf_counter() - started
            data = response.get_json() or {}
            sources = data.get("source", {})
            source_names = sorted(set(sources.values()))
            passed = (
                response.status_code == 200
                and data.get("status") == "ok"
                and data.get("matched_glosses") == expected_glosses
                and data.get("rendered_glosses") == data.get("matched_glosses")
                and not data.get("unmatched_tokens")
                and not data.get("failed_glosses")
                and elapsed <= 30
            )
            print(
                f"{text} | {data.get('status', 'http_error')} | "
                f"{data.get('matched_glosses', [])} | {source_names} | "
                f"{'PASS' if passed else 'FAIL'} ({elapsed:.2f}s)"
            )
            self.assertTrue(passed, f"Text-to-Sign failed for {text}: {data}")
            self.assertEqual(set(sources), set(data["matched_glosses"]))

        text = "khong_ton_tai_gloss_xyz"
        response = self.client.post(
            "/api/v1/text-to-sign",
            data=json.dumps({"text": text, "mode": "video"}),
            content_type="application/json",
        )
        data = response.get_json() or {}
        passed = (
            response.status_code == 200
            and data.get("status") == "no_match"
            and text in data.get("unmatched_tokens", [])
        )
        print(
            f"{text} | {data.get('status', 'http_error')} | "
            f"{data.get('matched_glosses', [])} | [] | "
            f"{'PASS' if passed else 'FAIL'}"
        )
        self.assertTrue(passed, f"Unsupported input was not handled: {data}")

    def test_text_to_sign_reports_known_gloss_without_video(self):
        response = self.client.post(
            "/api/v1/text-to-sign",
            data=json.dumps({"text": "anh trai", "mode": "video"}),
            content_type="application/json",
        )
        data = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["status"], "no_match")
        self.assertEqual(data["matched_glosses"], [])
        self.assertEqual(data["unmatched_tokens"], ["anh trai"])
        self.assertEqual(data["unrecognized_tokens"], [])
        self.assertIn("gloss có video", data["limitation_note"])

    def test_text_to_sign_clip_failure_returns_partial(self):
        with patch("backend_app.subprocess.run", side_effect=RuntimeError("ffmpeg failed")):
            response = self.client.post(
                "/api/v1/text-to-sign",
                data=json.dumps({"text": "địa chỉ", "mode": "video"}),
                content_type="application/json",
            )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "partial")
        self.assertEqual(data["matched_glosses"], ["địa chỉ"])
        self.assertEqual(data["rendered_glosses"], [])
        self.assertEqual(data["failed_glosses"], ["địa chỉ"])
        self.assertEqual(data["source"]["địa chỉ"], "SignConnect")

    def test_translate_gloss_sequence_applies_rules_to_full_context(self):
        response = self.client.post(
            "/api/v1/translate-gloss-sequence",
            data=json.dumps({"glosses": ["tôi", "hiểu", "không"]}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["gloss_sequence"], ["tôi", "hiểu", "không"])
        self.assertEqual(data["vietnamese"], "Tôi không hiểu.")
        self.assertEqual(
            [rule["rule_id"] for rule in data["applied_rules"]],
            ["R_NEG_INVERSION"],
        )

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
        self.assertEqual(
            VSLBackendService._detected_hand_sides(extracted[None, ...]),
            {"left": True, "right": False},
        )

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
        data = response.get_json()
        self.assertEqual(data["rendered_glosses"], ["tự tin"])
        video_path = ROOT / "frontend" / data["video_url"].lstrip("/")
        capture = cv2.VideoCapture(str(video_path))
        try:
            self.assertTrue(capture.isOpened())
            ok, frame = capture.read()
            self.assertTrue(ok)
            self.assertEqual(frame.shape[2], 3)
        finally:
            capture.release()

    def test_10_avatar_without_pose_returns_explicit_no_match(self):
        service = object.__new__(VSLBackendService)
        service.gloss_media = {"sample": {"video_path": "", "skeleton_path": ""}}

        result = service.render_text_to_video("sample", mode="avatar")

        self.assertEqual(result["status"], "no_match")
        self.assertIsNone(result["video_url"])
        self.assertEqual(result["missing_avatar_glosses"], ["sample"])

    def test_text_to_sign_avatar_falls_back_to_video_when_pose_is_missing(self):
        media_without_pose = {
            gloss: dict(item) for gloss, item in self.service.gloss_media.items()
        }
        media_without_pose["địa chỉ"]["skeleton_path"] = ""
        with patch.object(self.service, "gloss_media", media_without_pose):
            data = self.service.render_text_to_video("địa chỉ", mode="avatar")
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["mode"], "video")
        self.assertEqual(data["matched_glosses"], ["địa chỉ"])
        self.assertEqual(data["rendered_glosses"], ["địa chỉ"])
        self.assertEqual(data["missing_avatar_glosses"], ["địa chỉ"])
        self.assertIn("chuyển toàn bộ câu sang video mẫu", data["limitation_note"])
        self.assertTrue(data["video_url"])

    def test_text_to_sign_index_loads_optional_pose_manifest(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            video_path = temp_root / "sample.mp4"
            skeleton_path = temp_root / "sample.npz"
            text_manifest = temp_root / "text_to_sign.csv"
            skeleton_manifest = temp_root / "text_to_sign_skeleton.csv"
            video_path.write_bytes(b"video")
            skeleton_path.write_bytes(b"pose")
            pd.DataFrame([{
                "gloss": "sample",
                "video_path": str(video_path),
                "source": "SignConnect",
                "license": "MIT",
                "sample_id": "SignConnect:sample",
                "notes": "test",
            }]).to_csv(text_manifest, index=False)
            pd.DataFrame([{
                "sample_id": "SignConnect:sample",
                "skeleton_path": str(skeleton_path),
            }]).to_csv(skeleton_manifest, index=False)

            with (
                patch("backend_app.TEXT_TO_SIGN_MANIFEST_PATH", text_manifest),
                patch("backend_app.SKEL_MANIFEST_PATH", temp_root / "missing.csv"),
                patch(
                    "backend_app.TEXT_TO_SIGN_SKELETON_MANIFEST_PATH",
                    skeleton_manifest,
                ),
            ):
                media = self.service._build_gloss_media_index()

        self.assertEqual(media["sample"]["skeleton_path"], str(skeleton_path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
