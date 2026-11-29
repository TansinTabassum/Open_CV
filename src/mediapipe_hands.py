"""MediaPipe Hands tracking, landmark-based counting, and short vote smoothing."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from math import ceil, hypot
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np

from . import config

HAND_CONNECTIONS = tuple(mp.solutions.hands.HAND_CONNECTIONS)

Landmark = tuple[float, float, float]
PixelPoint = tuple[int, int]

# Landmark ids are fixed by the MediaPipe Hands 21-point topology.
THUMB_TIP = 4
THUMB_IP = 3
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20
WRIST = 0

FINGER_JOINTS = (
    (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_TIP),
)
FINGER_COLORS = (
    (65, 105, 255),
    (70, 220, 110),
    (30, 220, 245),
    (235, 190, 55),
    (235, 95, 205),
)


@dataclass(frozen=True)
class HandPose:
    """One hand's normalized landmarks, ROI pixel points, label, and raised digits."""

    landmarks: tuple[Landmark, ...]
    points: tuple[PixelPoint, ...]
    handedness: str
    raised_fingers: tuple[int, ...]

    @property
    def count(self) -> int:
        """Return the number of raised fingertips detected in this pose."""
        return len(self.raised_fingers)


def _landmark_distance(
    first: Landmark,
    second: Landmark,
    aspect_ratio: float,
) -> float:
    """Measure normalized image distance while compensating for frame aspect ratio."""
    return hypot((first[0] - second[0]) * aspect_ratio, first[1] - second[1])


def count_raised_fingers(
    landmarks: Sequence[Landmark],
    handedness: str = "Right",
    aspect_ratio: float = 1.0,
) -> tuple[int, ...]:
    """Return raised digit ids (thumb=0, index=1 ... pinky=4) from 21 landmarks.

    The four fingers must extend beyond their PIP joint and away from the wrist.
    The thumb uses MediaPipe's handedness label (for a mirrored selfie image) and
    distance from the index MCP, which distinguishes an extended thumb from one
    folded across the palm. Values are normalized image coordinates.
    """
    if len(landmarks) != 21:
        raise ValueError("MediaPipe Hands must provide exactly 21 landmarks")
    if aspect_ratio <= 0.0:
        raise ValueError("aspect_ratio must be positive")

    raised: list[int] = []
    wrist = landmarks[WRIST]
    for finger_id, (mcp_id, pip_id, tip_id) in enumerate(FINGER_JOINTS, start=1):
        mcp = landmarks[mcp_id]
        pip = landmarks[pip_id]
        tip = landmarks[tip_id]
        wrist_to_pip = _landmark_distance(wrist, pip, aspect_ratio)
        wrist_to_tip = _landmark_distance(wrist, tip, aspect_ratio)
        # Project PIP->TIP onto the MCP->PIP axis so slight hand rotation is supported.
        axis_x = (pip[0] - mcp[0]) * aspect_ratio
        axis_y = pip[1] - mcp[1]
        axis_length = hypot(axis_x, axis_y)
        if axis_length > 1e-6:
            tip_projection = (
                (tip[0] - pip[0]) * aspect_ratio * axis_x
                + (tip[1] - pip[1]) * axis_y
            ) / axis_length
        else:
            tip_projection = 0.0
        extends_along_finger = tip_projection > config.MP_FINGER_VERTICAL_MARGIN
        extends_past_joint = wrist_to_tip > wrist_to_pip + config.MP_FINGER_EXTENSION_MARGIN
        if extends_along_finger and extends_past_joint:
            raised.append(finger_id)

    thumb_tip = landmarks[THUMB_TIP]
    thumb_ip = landmarks[THUMB_IP]
    index_mcp = landmarks[INDEX_MCP]
    thumb_direction = thumb_tip[0] - thumb_ip[0]
    expected_direction = -1.0 if handedness.lower() == "right" else 1.0
    thumb_points_outward = thumb_direction * expected_direction > config.MP_THUMB_X_MARGIN
    thumb_extends_from_palm = (
        _landmark_distance(thumb_tip, index_mcp, aspect_ratio)
        > _landmark_distance(thumb_ip, index_mcp, aspect_ratio)
        + config.MP_THUMB_EXTENSION_MARGIN
    )
    if thumb_points_outward and thumb_extends_from_palm:
        raised.insert(0, 0)
    return tuple(raised)


class HandCountSmoother:
    """Display the rolling mode and hold ties at the last displayed count."""

    def __init__(self, window_size: int = config.MP_SMOOTHING_WINDOW) -> None:
        """Create a bounded count history for responsive majority voting."""
        if window_size < 1:
            raise ValueError("window_size must be at least one")
        self._counts: deque[int] = deque(maxlen=window_size)
        self._current: int | None = None
        self._pending_count: int | None = None
        self._pending_frames = 0

    def update(self, count: int) -> int:
        """Add a 0-to-5 observation and return the most stable recent count."""
        if not 0 <= count <= 5:
            raise ValueError("count must be between zero and five")
        self._counts.append(count)
        totals = Counter(self._counts)
        highest = max(totals.values())
        tied = {value for value, occurrences in totals.items() if occurrences == highest}
        candidate = (
            self._current
            if self._current in tied
            else next(value for value in reversed(self._counts) if value in tied)
        )
        if self._current is None:
            self._current = candidate
            return candidate
        if candidate == self._current:
            self._pending_count = None
            self._pending_frames = 0
            return self._current

        required_votes = max(1, ceil(len(self._counts) * config.MP_COUNT_MODE_MIN_RATIO))
        if totals[candidate] < required_votes:
            self._pending_count = None
            self._pending_frames = 0
            return self._current
        if self._pending_count == candidate:
            self._pending_frames += 1
        else:
            self._pending_count = candidate
            self._pending_frames = 1
        if self._pending_frames >= config.MP_COUNT_CHANGE_CONFIRMATIONS:
            self._current = candidate
            self._pending_count = None
            self._pending_frames = 0
        return self._current

    def reset(self) -> None:
        """Clear the vote window and displayed count."""
        self._counts.clear()
        self._current = None
        self._pending_count = None
        self._pending_frames = 0


class MediaPipeHandTracker:
    """Own the requested ``mp.solutions.hands.Hands`` video tracker."""

    def __init__(self) -> None:
        """Create a lightweight one-hand video tracker for real-time use."""
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=config.MP_MAX_HANDS,
            model_complexity=config.MP_MODEL_COMPLEXITY,
            min_detection_confidence=config.MP_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MP_MIN_TRACKING_CONFIDENCE,
        )

    def process(self, bgr_roi: np.ndarray) -> HandPose | None:
        """Track one hand in a BGR ROI and return its landmarks and raised digits."""
        if bgr_roi.size == 0:
            return None
        rgb_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2RGB)
        rgb_roi.flags.writeable = False
        results = self._hands.process(rgb_roi)
        if not results.multi_hand_landmarks:
            return None

        hand_landmarks = results.multi_hand_landmarks[0]
        normalized = tuple(
            (float(point.x), float(point.y), float(point.z))
            for point in hand_landmarks.landmark
        )
        height, width = bgr_roi.shape[:2]
        points = tuple(
            (
                min(width - 1, max(0, int(round(point[0] * width)))),
                min(height - 1, max(0, int(round(point[1] * height)))),
            )
            for point in normalized
        )
        handedness = "Right"
        if results.multi_handedness and results.multi_handedness[0].classification:
            handedness = results.multi_handedness[0].classification[0].label
        raised = count_raised_fingers(normalized, handedness, width / height)
        return HandPose(normalized, points, handedness, raised)

    def close(self) -> None:
        """Release MediaPipe's graph resources."""
        self._hands.close()