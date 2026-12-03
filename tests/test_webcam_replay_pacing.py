import unittest

import numpy as np

from scripts.evaluation.benchmark_webcam_e2e import (
    advance_inference_deadline,
    dropped_replay_frame_count,
    replay_frame_window,
)


class WebcamReplayPacingTests(unittest.TestCase):
    def test_sliding_window_wraps_recorded_clip_at_capture_fps(self):
        frames = [np.array([index]) for index in range(3)]

        window, start, end = replay_frame_window(frames, 4, 4)

        self.assertEqual([int(frame[0]) for frame in window], [1, 2, 0, 1])
        self.assertEqual((start, end), (1, 4))

    def test_dropped_frames_only_count_indices_skipped_by_all_windows(self):
        self.assertEqual(dropped_replay_frame_count(31, 2), 0)
        self.assertEqual(dropped_replay_frame_count(31, 40), 8)
        self.assertEqual(dropped_replay_frame_count(None, 40), 0)

    def test_busy_inference_skips_elapsed_request_ticks(self):
        deadline, dropped = advance_inference_deadline(1.2, 1.65, 0.2)

        self.assertAlmostEqual(deadline, 1.8)
        self.assertEqual(dropped, 3)

    def test_request_finishing_before_next_tick_does_not_drop_ticks(self):
        deadline, dropped = advance_inference_deadline(1.2, 1.15, 0.2)

        self.assertAlmostEqual(deadline, 1.2)
        self.assertEqual(dropped, 0)


if __name__ == "__main__":
    unittest.main()
