"""Pure Python geometry rules for finger counting and temporal smoothing."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from math import acos, ceil, degrees, hypot
from typing import Iterable

from . import config

Point = tuple[int, int]


@dataclass(frozen=True)
class DefectGeometry:
    """One convexity defect represented by its three points and pixel depth."""

    start: Point
    end: Point
    far: Point
    depth: float


@dataclass(frozen=True)
class FingerCountResult:
    """Finger count and the valid valleys used to reach that count."""

    fingers: int
    valid_defects: tuple[DefectGeometry, ...]
    solidity: float


def calculate_angle(start: Point, far: Point, end: Point) -> float:
    """Return the start-far-end angle in degrees, handling degenerate vectors."""
    start_length = hypot(start[0] - far[0], start[1] - far[1])
    end_length = hypot(end[0] - far[0], end[1] - far[1])
    if start_length == 0.0 or end_length == 0.0:
        return 180.0

    start_vector = (start[0] - far[0], start[1] - far[1])
    end_vector = (end[0] - far[0], end[1] - far[1])
    cosine = (
        start_vector[0] * end_vector[0] + start_vector[1] * end_vector[1]
    ) / (start_length * end_length)
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def count_fingers(
    defects: Iterable[DefectGeometry],
    contour_area: float,
    hull_area: float,
    bounding_box: tuple[int, int, int, int],
    topmost_y: int,
    centroid_y: float,
    fingertip_count: int | None = None,
    centroid_x: float | None = None,
    min_depth_ratio: float = config.MIN_DEFECT_DEPTH_RATIO,
    max_gap_angle: float = config.MAX_FINGER_GAP_ANGLE_DEGREES,
) -> FingerCountResult:
    """Count raised fingers from geometry without OpenCV calls or drawing.

    Deep, acute valleys between fingers contribute one finger each, plus one
    for an outer finger. With no valid valleys, a tall, low-solidity silhouette
    is classified as one raised finger; a compact, solid silhouette is a fist.
    The no-valley rule is deliberately conservative and assumes an upright hand.
    """
    x, y, width, height = bounding_box
    if width <= 0 or height <= 0 or contour_area <= 0.0 or hull_area <= 0.0:
        return FingerCountResult(0, (), 0.0)

    solidity = min(1.0, contour_area / hull_area)
    depth_threshold = height * min_depth_ratio
    center_x = x + width / 2.0 if centroid_x is None else centroid_x
    max_far_y = min(
        centroid_y + height * config.MAX_DEFECT_FAR_BELOW_CENTROID_RATIO,
        y + height * config.MAX_DEFECT_FAR_Y_RATIO,
    )
    accepted: list[DefectGeometry] = []
    for defect in defects:
        angle = calculate_angle(defect.start, defect.far, defect.end)
        endpoint_span = hypot(
            defect.start[0] - defect.end[0],
            defect.start[1] - defect.end[1],
        )
        centroid_distance = hypot(
            defect.far[0] - center_x,
            defect.far[1] - centroid_y,
        )
        upper_hand_region = (
            defect.far[1] <= max_far_y
            and max(defect.start[1], defect.end[1])
            <= centroid_y + height * config.MAX_DEFECT_FAR_BELOW_CENTROID_RATIO
        )
        if (
            angle < max_gap_angle
            and defect.depth > depth_threshold
            and endpoint_span >= height * config.MIN_DEFECT_ENDPOINT_SPAN_RATIO
            and centroid_distance <= height * config.MAX_DEFECT_CENTROID_DISTANCE_RATIO
            and upper_hand_region
        ):
            accepted.append(defect)

    if accepted:
        fingers = min(config.MAX_FINGER_COUNT, len(accepted) + 1)
    else:
        aspect_ratio = height / width
        top_is_high = topmost_y < centroid_y - height * config.SINGLE_FINGER_TOP_OFFSET_RATIO
        is_tall_projection = aspect_ratio >= config.SINGLE_FINGER_MIN_ASPECT_RATIO
        is_not_solid = solidity < config.SINGLE_FINGER_MAX_SOLIDITY
        fingers = int(is_tall_projection and top_is_high and is_not_solid)

    if fingertip_count is not None and fingertip_count > 0:
        if fingertip_count == 1:
            fingers = 1
            accepted.clear()
        elif fingers < fingertip_count + config.DEFECT_COUNT_CORROBORATION_MARGIN:
            fingers = min(config.MAX_FINGER_COUNT, fingertip_count)

    return FingerCountResult(fingers, tuple(accepted), solidity)


class PredictionSmoother:
    """Return a majority vote over the most recent finger predictions."""

    def __init__(self, window_size: int = config.SMOOTHING_WINDOW) -> None:
        """Create a bounded vote window; sizes below one are rejected."""
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self._predictions: deque[int] = deque(maxlen=window_size)
        self._stable_prediction: int | None = None
        self._missed_frames = 0
        self._pending_prediction: int | None = None
        self._pending_frames = 0

    def update(self, prediction: int) -> int:
        """Return the stable mode, requiring sustained majority to change counts."""
        if prediction < 0 or prediction > 5:
            raise ValueError("prediction must be between 0 and 5")
        self._missed_frames = 0
        self._predictions.append(prediction)
        totals = Counter(self._predictions)
        highest_count = max(totals.values())
        tied = {value for value, count in totals.items() if count == highest_count}
        candidate = (
            self._stable_prediction
            if self._stable_prediction in tied
            else next(value for value in reversed(self._predictions) if value in tied)
        )
        if self._stable_prediction is None:
            self._stable_prediction = candidate
            return candidate
        if candidate == self._stable_prediction:
            self._pending_prediction = None
            self._pending_frames = 0
            return self._stable_prediction

        required_votes = max(1, ceil(len(self._predictions) * config.COUNT_MODE_MIN_RATIO))
        if totals[candidate] < required_votes:
            self._pending_prediction = None
            self._pending_frames = 0
            return self._stable_prediction
        if self._pending_prediction == candidate:
            self._pending_frames += 1
        else:
            self._pending_prediction = candidate
            self._pending_frames = 1
        if self._pending_frames >= config.COUNT_CHANGE_CONFIRMATIONS:
            self._stable_prediction = candidate
            self._pending_prediction = None
            self._pending_frames = 0
        return self._stable_prediction

    @property
    def current(self) -> int | None:
        """Return the stable prediction until a short detection gap expires."""
        if self._missed_frames > config.MAX_MISSED_HAND_FRAMES:
            return None
        return self._stable_prediction

    def mark_missed(self) -> int | None:
        """Keep the last count through brief segmentation dropouts, then clear it."""
        self._missed_frames += 1
        if self._missed_frames > config.MAX_MISSED_HAND_FRAMES:
            self._predictions.clear()
            self._stable_prediction = None
            self._pending_prediction = None
            self._pending_frames = 0
        return self.current

    def reset(self) -> None:
        """Clear stored predictions after a camera or calibration reset."""
        self._predictions.clear()
        self._stable_prediction = None
        self._missed_frames = 0
        self._pending_prediction = None
        self._pending_frames = 0