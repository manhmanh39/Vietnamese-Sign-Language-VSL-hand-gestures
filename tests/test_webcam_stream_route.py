import base64
import unittest

import cv2
import numpy as np

from backend_app import create_app


class _FakeService:
    def predict_from_rgb_frames(
        self,
        frames_rgb,
        model_type="rgb",
        include_scores=False,
        pose_frames_rgb=None,
        pose_keypoints=None,
        reject_no_hands=False,
        allowed_glosses=None,
    ):
        return {
            "status": "recognized",
            "gloss": "xin_chao",
            "confidence": 0.8,
            "abstention_threshold": 0.5,
            "top3": [{"gloss": "xin_chao", "confidence": 0.8}],
            "latency_ms": 5.0,
            "preprocessing_latency_ms": 2.0,
            "model_inference_latency_ms": 3.0,
            "model_used": "rgb",
        }


class WebcamStreamRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(service=_FakeService()).test_client()
        ok, image = cv2.imencode(".jpg", np.zeros((12, 12, 3), dtype=np.uint8))
        self.assertTrue(ok)
        frame = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
        self.payload = {
            "session_id": "test-session",
            "model": "rgb",
            "frames": [frame, frame, frame],
        }

    def test_stream_route_waits_for_consensus_then_emits_once(self):
        first = self.client.post("/api/v1/webcam/stream", json=self.payload).get_json()
        second = self.client.post("/api/v1/webcam/stream", json=self.payload).get_json()
        third = self.client.post("/api/v1/webcam/stream", json=self.payload).get_json()

        self.assertEqual(first["status"], "uncertain")
        self.assertEqual(second["stable_gloss"], "xin_chao")
        self.assertEqual(second["emitted_gloss"], "xin_chao")
        self.assertIsNone(third["emitted_gloss"])

    def test_stream_route_rejects_missing_session_id(self):
        response = self.client.post(
            "/api/v1/webcam/stream", json={"frames": self.payload["frames"]}
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["status"], "error")

    def test_reset_route_clears_stream_consensus(self):
        self.client.post("/api/v1/webcam/stream", json=self.payload)
        stable = self.client.post(
            "/api/v1/webcam/stream", json=self.payload
        ).get_json()
        self.assertEqual(stable["stable_gloss"], "xin_chao")

        reset = self.client.post(
            "/api/v1/webcam/stream/reset",
            json={"session_id": self.payload["session_id"]},
        )
        after_reset = self.client.post(
            "/api/v1/webcam/stream", json=self.payload
        ).get_json()

        self.assertEqual(reset.status_code, 200)
        self.assertEqual(reset.get_json()["status"], "ok")
        self.assertIsNone(after_reset["stable_gloss"])

    def test_batch_prediction_returns_each_requested_model(self):
        response = self.client.post(
            "/api/v1/webcam/predict-frames",
            json={
                "frames": self.payload["frames"],
                "models": ["rgb"],
                "include_scores": False,
                "reset_pose_tracker": False,
            },
        )
        result = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["predictions"]["rgb"]["gloss"], "xin_chao")


if __name__ == "__main__":
    unittest.main()
