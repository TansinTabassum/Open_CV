"""Visual renderer tests for the MediaPipe hand overlay."""

from unittest.mock import patch

import numpy as np

from src.mediapipe_hands import FINGER_COLORS, HandPose
from src.ui import draw_mediapipe_hand_counter


def test_renderer_draws_roi_tip_marker_and_count_hud() -> None:
    points = tuple((35 + index % 5 * 8, 35 + index // 5 * 8) for index in range(21))
    points = list(points)
    points[5] = (45, 70)
    points[8] = (45, 30)
    pose = HandPose(
        landmarks=tuple((0.5, 0.5, 0.0) for _ in range(21)),
        points=tuple(points),
        handedness="Right",
        raised_fingers=(1,),
    )
    frame = np.zeros((300, 500, 3), dtype=np.uint8)
    labels: list[str] = []

    with patch(
        "src.ui._draw_text",
        side_effect=lambda _frame, text, *_args: labels.append(text),
    ):
        rendered = draw_mediapipe_hand_counter(
            frame,
            (280, 20, 460, 280),
            pose,
            1,
            28.5,
            ((5, 6), (6, 8)),
        )

    assert tuple(rendered[50, 325]) == FINGER_COLORS[1]
    assert "FINGERS COUNTED:" in labels
    assert "1" in labels
    assert "FPS: 28.5" in labels
    assert "q quit   s save   r reset" in labels
    assert tuple(rendered[20, 20]) != (0, 0, 0)