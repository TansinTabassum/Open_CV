"""Focused tests for pure finger geometry and prediction smoothing."""

import pytest

from src.finger_counter import (
    DefectGeometry,
    PredictionSmoother,
    calculate_angle,
    count_fingers,
)


def test_calculate_angle_uses_far_point_as_vertex() -> None:
    assert calculate_angle((0, 0), (0, 1), (1, 1)) == pytest.approx(90.0)


def test_calculate_angle_handles_zero_length_vector() -> None:
    assert calculate_angle((1, 1), (1, 1), (2, 2)) == 180.0


def test_count_fingers_classifies_compact_silhouette_as_fist() -> None:
    result = count_fingers([], 9000.0, 10000.0, (0, 0, 100, 100), 5, 50.0)
    assert result.fingers == 0


def test_count_fingers_uses_tall_projection_for_single_finger() -> None:
    result = count_fingers([], 7000.0, 10000.0, (0, 0, 60, 120), 0, 65.0)
    assert result.fingers == 1


def test_count_fingers_rejects_shallow_or_wide_defect() -> None:
    shallow = DefectGeometry((0, 0), (20, 0), (10, 10), 2.0)
    wide = DefectGeometry((-10, 0), (10, 0), (0, 5), 10.0)
    result = count_fingers(
        [shallow, wide], 8000.0, 10000.0, (0, 0, 100, 100), 0, 50.0
    )
    assert result.fingers == 0
    assert result.valid_defects == ()


def test_count_fingers_counts_acute_deep_valleys_and_caps_at_five() -> None:
    defect = DefectGeometry((-10, 0), (10, 0), (0, 20), 20.0)
    result = count_fingers(
        [defect] * 8, 8000.0, 10000.0, (0, 0, 100, 100), 0, 50.0
    )
    assert result.fingers == 5
    assert len(result.valid_defects) == 8


def test_single_tip_is_not_overruled_by_extra_defect_points() -> None:
    defects = [
        DefectGeometry((-10, 0), (10, 0), (0, 20), 20.0),
        DefectGeometry((20, 0), (40, 0), (30, 20), 20.0),
    ]
    result = count_fingers(
        defects,
        8000.0,
        10000.0,
        (0, 0, 100, 120),
        0,
        60.0,
        fingertip_count=1,
        centroid_x=50.0,
    )

    assert result.fingers == 1
    assert result.valid_defects == ()


def test_small_defect_excess_does_not_override_fingertip_count() -> None:
    defects = [
        DefectGeometry((-10, 0), (10, 0), (0, 20), 20.0),
        DefectGeometry((20, 0), (40, 0), (30, 20), 20.0),
    ]
    result = count_fingers(
        defects,
        8000.0,
        10000.0,
        (0, 0, 100, 120),
        0,
        60.0,
        fingertip_count=2,
        centroid_x=50.0,
    )

    assert result.fingers == 2


def test_smoother_returns_majority_and_keeps_stable_value_on_ties() -> None:
    smoother = PredictionSmoother(window_size=3)
    assert smoother.update(1) == 1
    assert smoother.update(2) == 1
    assert smoother.update(1) == 1
    assert smoother.update(2) == 1
    assert smoother.update(1) == 1
    assert smoother.update(2) == 1
    assert smoother.update(2) == 1
    assert smoother.update(2) == 2


def test_smoother_validates_window_and_prediction() -> None:
    with pytest.raises(ValueError):
        PredictionSmoother(window_size=0)
    with pytest.raises(ValueError):
        PredictionSmoother().update(6)


def test_smoother_holds_count_for_brief_detection_dropouts() -> None:
    smoother = PredictionSmoother(window_size=3)
    assert smoother.update(4) == 4
    assert smoother.mark_missed() == 4
    assert smoother.mark_missed() == 4
    assert smoother.mark_missed() == 4
    assert smoother.mark_missed() is None
    assert smoother.update(2) == 2


def test_nine_frame_mode_ignores_single_frame_noise() -> None:
    smoother = PredictionSmoother(window_size=9)
    for _ in range(9):
        assert smoother.update(1) == 1
    assert smoother.update(4) == 1
    assert smoother.update(1) == 1
    for _ in range(7):
        result = smoother.update(4)
    assert result == 4


def test_nine_frame_mode_does_not_follow_alternating_predictions() -> None:
    smoother = PredictionSmoother(window_size=9)
    outputs = [smoother.update(2) for _ in range(9)]
    outputs.extend(smoother.update(2 if index % 2 == 0 else 3) for index in range(30))

    assert set(outputs) == {2}


def test_nine_frame_mode_requires_sustained_new_majority() -> None:
    smoother = PredictionSmoother(window_size=9)
    for _ in range(9):
        smoother.update(1)

    changed = [smoother.update(4) for _ in range(20)]

    assert changed[:7] == [1] * 7
    assert changed[-1] == 4