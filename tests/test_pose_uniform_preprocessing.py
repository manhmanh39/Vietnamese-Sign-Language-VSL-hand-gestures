import unittest

import numpy as np

from scripts.training.train_pose_temporal_uniform_v4 import uniform_normalize


class UniformPosePreprocessingTests(unittest.TestCase):
    def test_uniform_normalizer_returns_model_input_dtype_and_shape(self):
        keypoints = np.zeros((11, 75, 3), dtype=np.float32)
        keypoints[:, 11, 0] = 0.4
        keypoints[:, 12, 0] = 0.6

        features = uniform_normalize(keypoints, seq_len=32)

        self.assertEqual(features.shape, (32, 75, 7))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
