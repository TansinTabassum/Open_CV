"""End-to-end tests for synthetic upright hand silhouettes."""

import cv2
import numpy as np
import pytest
from unittest.mock import patch

from src import config
from src.finger_counter import (
    DefectGeometry,
    FingerCountResult,
    calculate_angle,
    count_fingers,
)
from src.hand_detector import detect_hand
from src.preprocessing import preprocess_roi
from src.ui import draw_frame, roi_bounds


def _make_hand_mask(finger_count: int) -> np.ndarray:
    """Create a palm with the requested number of separated raised fingers."""
    mask = np.zeros((240, 240), dtype=np.uint8)
    cv2.ellipse(mask, (120, 157), (68, 61), 0, 0, 360, 255, -1)
    if finger_count == 0:
        return mask

    finger_positions = np.linspace(72, 168, finger_count, dtype=int)
    tip_heights = (42, 30, 36, 32, 48)
    for position, tip_y in zip(finger_positions, tip_heights):
        radius = 9
        cv2.rectangle(mask, (position - radius, tip_y + radius), (position + radius, 130), 255, -1)
        cv2.circle(mask, (position, tip_y + radius), radius, 255, -1)
    return mask


def _make_hand_with_sideways_thumb(upright_count: int) -> np.ndarray:
    """Add a lateral thumb to four upright fingers and a palm."""
    mask = _make_hand_mask(upright_count)
    cv2.line(mask, (66, 133), (31, 108), 255, 18)
    cv2.circle(mask, (31, 108), 9, 255, -1)
    return mask


def _make_close_four_finger_hand() -> np.ndarray:
    """Create four raised fingers with narrow, realistic gaps between them."""
    mask = np.zeros((240, 240), dtype=np.uint8)
    cv2.ellipse(mask, (120, 157), (68, 61), 0, 0, 360, 255, -1)
    for position, tip_y in zip((92, 110, 128, 146), (42, 30, 36, 32)):
        radius = 7
        cv2.rectangle(mask, (position - radius, tip_y + radius), (position + radius, 130), 255, -1)
        cv2.circle(mask, (position, tip_y + radius), radius, 255, -1)
    return mask


def _make_very_close_four_finger_hand() -> np.ndarray:
    """Create four distinct narrow fingertips separated by only two pixels."""
    mask = np.zeros((240, 240), dtype=np.uint8)
    cv2.ellipse(mask, (120, 157), (68, 61), 0, 0, 360, 255, -1)
    for position, tip_y in zip((102, 114, 126, 138), (38, 32, 35, 40)):
        radius = 5
        cv2.rectangle(mask, (position - radius, tip_y + radius), (position + radius, 130), 255, -1)
        cv2.circle(mask, (position, tip_y + radius), radius, 255, -1)
    return mask


@pytest.mark.parametrize("expected_count", range(6))
def test_synthetic_upright_hand_is_counted(expected_count: int) -> None:
    """Verify the complete contour and pure-count path for 0 through 5 fingers."""
    detection = detect_hand(_make_hand_mask(expected_count))
    assert detection is not None
    assert len(detection.tip_points) == expected_count

    result = count_fingers(
        detection.defects,
        detection.contour_area,
        detection.hull_area,
        detection.bounding_box,
        detection.topmost_y,
        detection.centroid_y,
        fingertip_count=len(detection.tip_points),
    )
    defect_angles = tuple(
        (defect.depth, calculate_angle(defect.start, defect.far, defect.end))
        for defect in detection.defects
    )
    assert result.fingers == expected_count, f"raw defect depth/angles: {defect_angles}"


@pytest.mark.parametrize("expected_count", range(6))
def test_full_skin_segmentation_preserves_finger_count(expected_count: int) -> None:
    """Exercise skin thresholds and morphology before counting each synthetic pose."""
    hand = _make_hand_mask(expected_count)
    roi = np.zeros((*hand.shape, 3), dtype=np.uint8)
    row_colors = np.linspace((55, 85, 125), (115, 155, 215), hand.shape[0]).astype(np.uint8)
    roi[hand > 0] = np.broadcast_to(row_colors[:, None, :], roi.shape)[hand > 0]
    if expected_count:
        roi[86:88][hand[86:88] > 0] = 0
    _, _, cleaned_mask = preprocess_roi(
        roi,
        config.HSV_LOWER_DEFAULT,
        config.HSV_UPPER_DEFAULT,
    )

    detection = detect_hand(cleaned_mask)
    assert detection is not None
    if expected_count:
        assert detection.topmost_y <= 50
    result = count_fingers(
        detection.defects,
        detection.contour_area,
        detection.hull_area,
        detection.bounding_box,
        detection.topmost_y,
        detection.centroid_y,
        fingertip_count=len(detection.tip_points),
        centroid_x=detection.centroid_x,
    )
    assert result.fingers == expected_count


def test_five_finger_hand_with_mixed_skin_tones_stays_one_contour() -> None:
    hand = _make_hand_mask(5)
    roi = np.zeros((*hand.shape, 3), dtype=np.uint8)
    split = hand.shape[1] // 2
    roi[:, :split][hand[:, :split] > 0] = (60, 70, 190)
    roi[:, split:][hand[:, split:] > 0] = (90, 180, 180)
    _, _, cleaned_mask = preprocess_roi(
        roi,
        config.HSV_LOWER_DEFAULT,
        config.HSV_UPPER_DEFAULT,
    )

    detection = detect_hand(cleaned_mask)

    assert detection is not None
    assert len(detection.tip_points) == 5
    result = count_fingers(
        detection.defects,
        detection.contour_area,
        detection.hull_area,
        detection.bounding_box,
        detection.topmost_y,
        detection.centroid_y,
        fingertip_count=len(detection.tip_points),
        centroid_x=detection.centroid_x,
    )
    assert result.fingers == 5


@pytest.mark.parametrize(("upright_count", "expected_count"), ((1, 2), (2, 3), (4, 5)))
def test_sideways_thumb_is_detected_and_counted(
    upright_count: int,
    expected_count: int,
) -> None:
    """Count a lateral thumb with either two or four upright fingers."""
    detection = detect_hand(_make_hand_with_sideways_thumb(upright_count))
    assert detection is not None
    assert len(detection.tip_points) == expected_count
    assert any(point[0] < 50 for point in detection.tip_points)

    result = count_fingers(
        detection.defects,
        detection.contour_area,
        detection.hull_area,
        detection.bounding_box,
        detection.topmost_y,
        detection.centroid_y,
        fingertip_count=len(detection.tip_points),
        centroid_x=detection.centroid_x,
    )
    assert result.fingers == expected_count


def test_close_four_raised_fingers_remain_separate() -> None:
    detection = detect_hand(_make_close_four_finger_hand())
    assert detection is not None
    assert len(detection.tip_points) == 4

    result = count_fingers(
        detection.defects,
        detection.contour_area,
        detection.hull_area,
        detection.bounding_box,
        detection.topmost_y,
        detection.centroid_y,
        fingertip_count=len(detection.tip_points),
        centroid_x=detection.centroid_x,
    )
    assert result.fingers == 4


def test_very_close_four_tips_are_not_suppressed_by_spacing() -> None:
    detection = detect_hand(_make_very_close_four_finger_hand())
    assert detection is not None
    assert len(detection.tip_points) == 4


def test_detector_survives_invalid_convexity_defect_indices() -> None:
    with patch(
        "src.hand_detector.cv2.convexityDefects",
        side_effect=cv2.error("simulated non-monotonic hull indices"),
    ):
        detection = detect_hand(_make_hand_mask(2))

    assert detection is not None
    assert detection.hull_area > 0.0
    assert detection.defects == ()


def test_valid_valleys_recover_count_when_tip_profile_is_partial() -> None:
    gaps = tuple(
        DefectGeometry(
            (center_x - 10, 30),
            (center_x + 10, 30),
            (center_x, 50),
            25.0,
        )
        for center_x in (30, 60, 90)
    )

    result = count_fingers(
        gaps,
        9000.0,
        12000.0,
        (0, 0, 120, 160),
        0,
        80.0,
        fingertip_count=2,
        centroid_x=60.0,
    )

    assert len(result.valid_defects) == 3
    assert result.fingers == 4


def test_wrist_edge_defect_is_not_a_finger_gap() -> None:
    upper_gap = DefectGeometry((20, 25), (40, 25), (30, 45), 20.0)
    wrist_gap = DefectGeometry((10, 95), (30, 95), (20, 115), 20.0)

    result = count_fingers(
        [upper_gap, wrist_gap],
        6000.0,
        8000.0,
        (0, 0, 100, 120),
        0,
        60.0,
    )

    assert result.valid_defects == (upper_gap,)
    assert result.fingers == 2


def test_ui_draws_only_accepted_defect_points() -> None:
    detection = detect_hand(_make_hand_mask(2))
    assert detection is not None
    valid_gap = DefectGeometry((20, 25), (40, 25), (30, 45), 20.0)
    invalid_wrist = DefectGeometry((10, 95), (30, 95), (20, 115), 20.0)
    result = FingerCountResult(2, (valid_gap,), 0.8)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    x1, y1, _, _ = roi_bounds(frame.shape)

    draw_frame(frame, detection, result.fingers, 30.0, result)

    assert tuple(frame[y1 + 45, x1 + 30]) == (40, 40, 255)
    assert tuple(frame[y1 + 25, x1 + 20]) == config.COLOR_ROI
    assert tuple(frame[y1 + 25, x1 + 40]) == config.COLOR_ROI
    assert tuple(frame[y1 + 115, x1 + 20]) != (40, 40, 255)


def test_blue_outline_traces_hand_contour_not_hull_bridge() -> None:
    detection = detect_hand(_make_hand_mask(2))
    assert detection is not None
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    x1, y1, _, _ = roi_bounds(frame.shape)
    contour_x, contour_y = (int(value) for value in detection.contour[0, 0])

    draw_frame(frame, detection, 2, 29.0)

    assert np.any(np.all(frame == config.COLOR_HULL, axis=2))
    assert tuple(frame[y1 + contour_y, x1 + contour_x]) != config.COLOR_DEFECT
    hull_bridge_pixel = (y1 + 36, x1 + 120)
    assert tuple(frame[hull_bridge_pixel[0], hull_bridge_pixel[1]]) != config.COLOR_HULL


@pytest.mark.parametrize("expected_count", range(6))
def test_professional_hud_displays_the_exact_supplied_count(expected_count: int) -> None:
    labels: list[str] = []
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    with patch("src.ui._draw_text", side_effect=lambda _frame, text, *_args: labels.append(text)):
        draw_frame(frame, None, expected_count, 29.4)

    assert "FINGER COUNT" in labels
    assert str(expected_count) in labels