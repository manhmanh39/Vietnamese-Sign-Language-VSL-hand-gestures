import unittest

import numpy as np

from src.runtime.webcam_streaming import WebcamPoseSessionCache, WebcamStreamSmoother


class WebcamStreamSmootherTests(unittest.TestCase):
    def setUp(self):
        self.smoother = WebcamStreamSmoother(confidence_threshold=0.5)

    def predict(self, gloss, confidence=0.8, status="recognized"):
        return {"gloss": gloss, "confidence": confidence, "status": status}

    def test_requires_consensus_and_suppresses_repeated_emissions(self):
        first = self.smoother.update("session", self.predict("xin_chao"))
        second = self.smoother.update("session", self.predict("xin_chao"))
        third = self.smoother.update("session", self.predict("xin_chao"))

        self.assertIsNone(first["stable_gloss"])
        self.assertEqual(second["stable_gloss"], "xin_chao")
        self.assertEqual(second["emitted_gloss"], "xin_chao")
        self.assertIsNone(third["emitted_gloss"])

    def test_abstention_releases_stable_gloss_after_repeated_misses(self):
        self.smoother.update("session", self.predict("xin_chao"))
        self.smoother.update("session", self.predict("xin_chao"))
        self.smoother.update("session", self.predict("?", 0.2, "uncertain"))
        released = self.smoother.update(
            "session", self.predict("?", 0.2, "uncertain")
        )

        self.assertIsNone(released["stable_gloss"])
        self.assertEqual(released["status"], "uncertain")

    def test_sessions_are_isolated(self):
        self.smoother.update("one", self.predict("xin_chao"))
        other = self.smoother.update("two", self.predict("xin_chao"))

        self.assertIsNone(other["stable_gloss"])

    def test_smoothing_uses_five_update_window(self):
        for _ in range(7):
            result = self.smoother.update("session", self.predict("xin_chao"))

        self.assertEqual(result["history_size"], 5)


class WebcamPoseSessionCacheTests(unittest.TestCase):
    def test_reuses_overlapping_frames_and_processes_only_new_frames(self):
        processed = []
        closed = []

        def extract(tracker, frame):
            self.assertIsNotNone(tracker)
            processed.append(int(frame[0, 0, 0]))
            return np.full((75, 3), frame[0, 0, 0], dtype=np.float32)

        cache = WebcamPoseSessionCache(
            tracker_factory=object,
            frame_extractor=extract,
            tracker_closer=closed.append,
        )
        frames = np.arange(4, dtype=np.uint8).reshape(4, 1, 1, 1)

        first, first_new = cache.update("session", frames[:3])
        second, second_new = cache.update("session", frames[1:])

        self.assertEqual(first.shape, (3, 75, 3))
        self.assertEqual(first_new, 3)
        self.assertEqual(second_new, 1)
        self.assertEqual(processed, [0, 1, 2, 3])
        np.testing.assert_array_equal(second[:, 0, 0], [1, 2, 3])
        self.assertEqual(closed, [])

        cache.reset("session")
        self.assertEqual(len(closed), 1)


if __name__ == "__main__":
    unittest.main()
