"""Visual renderer, HUD layout, compositing, and performance tests."""

from time import perf_counter
from unittest.mock import patch

import numpy as np

from src.mediapipe_hands import FINGER_COLORS, HAND_CONNECTIONS, HandPose
from src.ui import (
    PremiumFingerCounterUI,
    blend_overlay,
    draw_mediapipe_hand_counter,
    roi_bounds,
)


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


def test_blend_overlay_clips_safely_and_avoids_uint8_overflow() -> None:
    frame = np.full((60, 80, 3), 240, dtype=np.uint8)
    overlay = np.full((30, 40, 3), 200, dtype=np.uint8)
    blend_overlay(frame, overlay, 0.5, (20, 15, 60, 45))
    assert frame.dtype == np.uint8
    assert tuple(frame[30, 40]) == (220, 220, 220)
    assert tuple(frame[0, 0]) == (240, 240, 240)


def test_hud_layout_margins_themes_and_under_5ms_draw_time() -> None:
    roi = roi_bounds((480, 640, 3))
    points = tuple((40 + index * 5, 60 + (index % 4) * 20) for index in range(21))
    pose = HandPose(
        landmarks=tuple((0.5, 0.5, 0.0) for _ in range(21)),
        points=points,
        handedness="Right",
        raised_fingers=(0, 1, 2),
    )

    ui = PremiumFingerCounterUI("Teal Night")
    sample = np.full((480, 640, 3), 80, dtype=np.uint8)
    ui.render(sample.copy(), roi, pose, 3, 30.0, HAND_CONNECTIONS, now=10.0)

    # Confirm at least 12px clearance between ROI and every HUD element
    assert roi[0] - ui._card_rect[2] >= 12
    assert roi[1] - ui._status_rect[3] >= 12
    assert ui._bottom_rect[1] - roi[3] >= 12

    assert ui.toggle_theme() == "Gold Noir"
    ui.render(sample.copy(), roi, None, 0, 30.0, HAND_CONNECTIONS, now=10.0)

    timings_ms = []
    for _ in range(50):
        buf = sample.copy()
        start = perf_counter()
        ui.render(buf, roi, pose, 3, 30.0, HAND_CONNECTIONS, now=10.0)
        timings_ms.append((perf_counter() - start) * 1000.0)

    avg_ms = sum(timings_ms) / len(timings_ms)
    print(f"\nAverage HUD render time (640x480): {avg_ms:.3f} ms")
    assert avg_ms < 5.0