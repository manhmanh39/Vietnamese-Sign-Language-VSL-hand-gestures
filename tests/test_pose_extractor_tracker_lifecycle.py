import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.scripts import extract_skeleton_viesign10k_mediapipe as extractor


class FakeCapture:
    def __init__(self, _path):
        self.frames = [np.zeros((2, 2, 3), dtype=np.uint8), None]
        self.released = False

    def read(self):
        frame = self.frames.pop(0)
        return frame is not None, frame

    def release(self):
        self.released = True


class FakeTracker:
    def __init__(self):
        self.closed = False
        self.process_calls = 0

    def process(self, _rgb):
        self.process_calls += 1
        return SimpleNamespace(
            pose_landmarks=None,
            left_hand_landmarks=None,
            right_hand_landmarks=None,
        )

    def close(self):
        self.closed = True


class PoseExtractorTrackerLifecycleTests(unittest.TestCase):
    def test_tracker_is_fresh_and_closed_for_each_video(self):
        captures = []
        trackers = []

        def make_capture(path):
            capture = FakeCapture(path)
            captures.append(capture)
            return capture

        def make_tracker():
            tracker = FakeTracker()
            trackers.append(tracker)
            return tracker

        with (
            patch.object(extractor.cv2, "VideoCapture", side_effect=make_capture),
            patch.object(extractor, "create_holistic_tracker", side_effect=make_tracker),
        ):
            first = extractor.extract_one_video("first.mp4")
            second = extractor.extract_one_video("second.mp4")

        self.assertEqual(first.shape, (1, 75, 3))
        self.assertEqual(second.shape, (1, 75, 3))
        self.assertEqual(len(trackers), 2)
        self.assertTrue(all(tracker.closed for tracker in trackers))
        self.assertTrue(all(capture.released for capture in captures))


if __name__ == "__main__":
    unittest.main()
