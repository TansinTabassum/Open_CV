"""Camera-independent tests for 21-point MediaPipe finger counting."""

from math import cos, radians, sin

import numpy as np
import pytest

from src.mediapipe_hands import (
    HandCountSmoother,
    MediaPipeHandTracker,
    count_raised_fingers,
)


def _landmarks(raised_fingers: int, thumb_raised: bool = False):
    """Build normalized upright landmarks for count-rule regression tests."""
    points = [(0.5, 0.72, 0.0) for _ in range(21)]
    points[0] = (0.5, 0.9, 0.0)

    finger_data = (
        (5, 6, 8, 0.34),
        (9, 10, 12, 0.45),
        (13, 14, 16, 0.56),
        (17, 18, 20, 0.67),
    )
    for ordinal, (mcp, pip, tip, x) in enumerate(finger_data):
        points[mcp] = (x, 0.66, 0.0)
        if ordinal < raised_fingers:
            points[pip] = (x, 0.42, 0.0)
            points[tip] = (x, 0.19, 0.0)
        else:
            points[pip] = (x, 0.48, 0.0)
            points[tip] = (x + 0.02, 0.60, 0.0)

    points[2] = (0.43, 0.69, 0.0)
    points[3] = (0.37, 0.66, 0.0)
    points[4] = (0.22, 0.59, 0.0) if thumb_raised else (0.45, 0.65, 0.0)
    return tuple(points)


@pytest.mark.parametrize("count", range(5))
def test_counts_upright_fingers_from_one_to_four(count: int) -> None:
    assert count_raised_fingers(_landmarks(count), "Right") == tuple(range(1, count + 1))


def test_counts_all_five_including_extended_thumb() -> None:
    assert count_raised_fingers(_landmarks(4, thumb_raised=True), "Right") == (0, 1, 2, 3, 4)


def test_folded_thumb_does_not_add_a_count() -> None:
    assert count_raised_fingers(_landmarks(2, thumb_raised=False), "Right") == (1, 2)


def test_left_hand_thumb_direction_is_respected() -> None:
    points = list(_landmarks(0))
    points[3] = (0.63, 0.66, 0.0)
    points[4] = (0.78, 0.59, 0.0)
    assert count_raised_fingers(tuple(points), "Left") == (0,)


def test_landmark_count_requires_the_complete_hand_topology() -> None:
    with pytest.raises(ValueError, match="21 landmarks"):
        count_raised_fingers(((0.5, 0.5, 0.0),) * 20)


def test_seven_frame_smoother_ignores_single_glitches_and_updates_quickly() -> None:
    smoother = HandCountSmoother(window_size=7)
    assert smoother.update(1) == 1
    assert smoother.update(4) == 1
    assert smoother.update(1) == 1
    assert smoother.update(1) == 1
    assert smoother.update(1) == 1
    assert smoother.update(1) == 1
    assert smoother.update(1) == 1
    assert smoother.update(4) == 1
    assert smoother.update(4) == 1
    assert smoother.update(4) == 1
    assert smoother.update(4) == 1
    assert smoother.update(4) == 1
    assert smoother.update(4) == 4


def test_smoother_rejects_out_of_range_counts() -> None:
    smoother = HandCountSmoother()
    with pytest.raises(ValueError, match="zero and five"):
        smoother.update(6)


def test_mediapipe_hands_graph_initializes_and_processes_blank_roi() -> None:
    tracker = MediaPipeHandTracker()
    try:
        assert tracker.process(np.zeros((240, 320, 3), dtype=np.uint8)) is None
    finally:
        tracker.close()


def _rotate_landmarks(points, angle_degrees: float):
    """Rotate normalized landmarks around the wrist/palm center (0.5, 0.7)."""
    rad = radians(angle_degrees)
    c, s = cos(rad), sin(rad)
    cx, cy = 0.5, 0.7
    rotated = []
    for x, y, z in points:
        dx, dy = x - cx, y - cy
        rotated.append((cx + dx * c - dy * s, cy + dx * s + dy * c, z))
    return tuple(rotated)


def test_counts_specific_gestures_zero_one_two_three_five_and_handedness() -> None:
    # Fist = 0
    assert count_raised_fingers(_landmarks(0, thumb_raised=False), "Right") == ()
    # Index = 1
    assert count_raised_fingers(_landmarks(1, thumb_raised=False), "Right") == (1,)
    # Victory = 2
    assert count_raised_fingers(_landmarks(2, thumb_raised=False), "Right") == (1, 2)
    # Thumb + Index + Pinky = 3
    pts = list(_landmarks(1, thumb_raised=True))
    pts[18] = (0.67, 0.42, 0.0)
    pts[20] = (0.67, 0.19, 0.0)
    assert count_raised_fingers(tuple(pts), "Right") == (0, 1, 4)
    # Open palm = 5 (both Right and mirrored Left)
    right_palm = _landmarks(4, thumb_raised=True)
    assert count_raised_fingers(right_palm, "Right") == (0, 1, 2, 3, 4)
    left_palm = tuple((1.0 - x, y, z) for x, y, z in right_palm)
    assert count_raised_fingers(left_palm, "Left") == (0, 1, 2, 3, 4)


def test_counts_slightly_rotated_hand_without_requiring_upright_vertical() -> None:
    victory_tilted = _rotate_landmarks(_landmarks(2, thumb_raised=False), 32.0)
    assert count_raised_fingers(victory_tilted, "Right") == (1, 2)
    palm_tilted = _rotate_landmarks(_landmarks(4, thumb_raised=True), -28.0)
    assert count_raised_fingers(palm_tilted, "Right") == (0, 1, 2, 3, 4)


def test_smoother_retains_current_count_on_tie_and_resets() -> None:
    smoother = HandCountSmoother(window_size=6)
    for _ in range(3):
        assert smoother.update(2) == 2
    for _ in range(3):
        # 3 votes for 2 vs 3 votes for 4 -> tie retains 2
        assert smoother.update(4) == 2
    smoother.reset()
    assert smoother.update(5) == 5
