import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from benchmark_webcam_models import sample_raw_rgb_frames


class _FakeCapture:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0

    def isOpened(self):
        return True

    def get(self, _property):
        return len(self.frames)

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def release(self):
        pass


class WebcamModelSamplingTests(unittest.TestCase):
    def test_raw_rgb_sampler_preserves_training_temporal_crop_and_resolution(self):
        frames = [
            np.full((12, 20, 3), index, dtype=np.uint8)
            for index in range(100)
        ]
        start = int(len(frames) * 0.08)
        end = int(len(frames) * 0.92)
        indices = np.linspace(start, end - 1, 16, dtype=int)
        expected = np.stack(
            [
                cv2.cvtColor(frames[index], cv2.COLOR_BGR2RGB)
                for index in indices
            ]
        )

        with patch(
            "benchmark_webcam_models.cv2.VideoCapture",
            return_value=_FakeCapture(frames),
        ):
            actual = sample_raw_rgb_frames(Path("synthetic.mp4"))

        self.assertEqual(actual.shape, (16, 12, 20, 3))
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
