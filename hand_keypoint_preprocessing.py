"""Compatibility preprocessing for MediaPipe Holistic hand landmarks."""

import numpy as np


def repair_hand_keypoints(keypoints: np.ndarray, max_gap: int = 2) -> np.ndarray:
    """Mark detected hands visible and interpolate only short, bounded gaps."""
    if max_gap < 0:
        raise ValueError("max_gap must be non-negative.")
    repaired = np.nan_to_num(
        np.asarray(keypoints, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).copy()
    if repaired.ndim != 3 or repaired.shape[1:] != (75, 3):
        raise ValueError("keypoints must have shape (T, 75, 3).")

    for offset in (33, 54):
        hand = repaired[:, offset:offset + 21]
        detected = np.any(np.abs(hand[:, :, :2]) > 1e-6, axis=(1, 2))
        index = 0
        while index < len(hand):
            if detected[index]:
                index += 1
                continue
            start = index
            while index < len(hand) and not detected[index]:
                index += 1
            gap = index - start
            if (
                max_gap
                and gap <= max_gap
                and start > 0
                and index < len(hand)
                and detected[start - 1]
                and detected[index]
            ):
                before = hand[start - 1, :, :2].copy()
                after = hand[index, :, :2].copy()
                for step in range(1, gap + 1):
                    alpha = step / (gap + 1)
                    hand[start + step - 1, :, :2] = (
                        before * (1.0 - alpha) + after * alpha
                    )
                    detected[start + step - 1] = True

        hand[detected, :, 2] = 1.0

    return repaired
