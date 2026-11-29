"""Camera-independent tests for 21-point MediaPipe finger counting."""

import pytest
import numpy as np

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
