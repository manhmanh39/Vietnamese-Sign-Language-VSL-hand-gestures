import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from scripts.evaluation.benchmark_webcam_models import accuracy_metrics, sample_raw_rgb_frames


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
            "scripts.evaluation.benchmark_webcam_models.cv2.VideoCapture",
            return_value=_FakeCapture(frames),
        ):
            actual = sample_raw_rgb_frames(Path("synthetic.mp4"))

        self.assertEqual(actual.shape, (16, 12, 20, 3))
        np.testing.assert_array_equal(actual, expected)

    def test_no_match_is_counted_as_an_incorrect_abstention(self):
        probabilities = np.array(
            [
                [0.1, 0.8, 0.1],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        labels = np.array([1, 2], dtype=np.int64)

        metrics = accuracy_metrics(
            probabilities,
            labels,
            valid_predictions=np.array([True, False]),
        )

        self.assertEqual(metrics["top1"], 0.5)
        self.assertEqual(metrics["top5"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
