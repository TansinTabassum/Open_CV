"""Frame annotations and optional binary-mask window."""

from __future__ import annotations

import cv2
import numpy as np

from . import config
from .finger_counter import FingerCountResult
from .hand_detector import HandDetection
from .mediapipe_hands import FINGER_COLORS, HandPose


def roi_bounds(frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Calculate the right-side ROI rectangle from the actual frame size."""
    height, width = frame_shape[:2]
    return (
        int(width * config.ROI_LEFT_RATIO),
        int(height * config.ROI_TOP_RATIO),
        int(width * config.ROI_RIGHT_RATIO),
        int(height * config.ROI_BOTTOM_RATIO),
    )


def draw_frame(
    frame: np.ndarray,
    detection: HandDetection | None,
    finger_count: int | None,
    fps: float,
    finger_result: FingerCountResult | None = None,
) -> np.ndarray:
    """Draw ROI, hand geometry, count/status, FPS, and key help on a frame."""
    x1, y1, x2, y2 = roi_bounds(frame.shape)
    cv2.rectangle(frame, (x1, y1), (x2, y2), config.COLOR_ROI, 2)

    if detection is not None:
        offset = (x1, y1)
        cv2.drawContours(
            frame, [detection.contour], -1, config.COLOR_HULL, 2, offset=offset
        )
        cv2.drawContours(
            frame, [detection.contour], -1, config.COLOR_CONTOUR, 1, offset=offset
        )
        for defect in finger_result.valid_defects if finger_result is not None else ():
            point = (defect.far[0] + x1, defect.far[1] + y1)
            cv2.circle(frame, point, config.DEFECT_MARKER_RADIUS, config.COLOR_DEFECT, -1)
            contour_y_limit = (
                detection.bounding_box[1]
                + detection.bounding_box[3] * config.FINGERTIP_MAX_Y_RATIO
            )
            for candidate in (defect.start, defect.end):
                if candidate[1] <= contour_y_limit:
                    cv2.circle(
                        frame,
                        (candidate[0] + x1, candidate[1] + y1),
                        config.TIP_MARKER_RADIUS,
                        config.COLOR_ROI,
                        -1,
                    )
        for point in detection.tip_points:
            cv2.circle(
                frame,
                (point[0] + x1, point[1] + y1),
                config.TIP_MARKER_RADIUS,
                config.COLOR_ROI,
                -1,
            )

    _draw_count_hud(frame, finger_count, fps)
    help_text = "q quit | c calibrate | t thresholds | m mask | s screenshot | r reset"
    _draw_text(frame, help_text, (24, frame.shape[0] - 18), 0.48, config.COLOR_TEXT)
    return frame


def _draw_count_hud(frame: np.ndarray, finger_count: int | None, fps: float) -> None:
    """Draw a compact, high-contrast count panel that remains readable on video."""
    left = config.HUD_MARGIN
    top = config.HUD_MARGIN
    right = left + config.HUD_WIDTH
    bottom = top + config.HUD_HEIGHT
    panel = frame[top:bottom, left:right]
    overlay = np.full_like(panel, config.HUD_BACKGROUND)
    cv2.addWeighted(overlay, 0.88, panel, 0.12, 0, panel)
    cv2.rectangle(frame, (left, top), (right, bottom), config.COLOR_HULL, 1)

    _draw_text(
        frame,
        "FINGER COUNT",
        (left + 12, top + 24),
        0.48,
        config.HUD_LABEL_COLOR,
    )
    count_text = "NO HAND" if finger_count is None else str(finger_count)
    count_scale = 0.78 if finger_count is None else 1.35
    _draw_text(
        frame,
        count_text,
        (left + 12, top + 78),
        count_scale,
        config.COLOR_TEXT,
    )
    _draw_text(
        frame,
        f"FPS {fps:.1f}",
        (left + 116, top + 79),
        0.48,
        config.HUD_LABEL_COLOR,
    )


def show_mask(mask: np.ndarray, visible: bool) -> None:
    """Show the cleaned binary mask when requested."""
    if visible:
        cv2.imshow(config.WINDOW_MASK, mask)


def hide_mask() -> None:
    """Close the mask window once when the user toggles it off."""
    try:
        cv2.destroyWindow(config.WINDOW_MASK)
    except cv2.error:
        pass


def draw_mediapipe_hand_counter(
    frame: np.ndarray,
    roi_bounds_xyxy: tuple[int, int, int, int],
    pose: HandPose | None,
    finger_count: int,
    fps: float,
    hand_connections: object,
) -> np.ndarray:
    """Render the ROI, 21-point hand skeleton, raised-finger rays, tips, and HUD."""
    left, top, right, bottom = roi_bounds_xyxy
    cv2.rectangle(frame, (left, top), (right, bottom), config.MP_WHITE, 1, cv2.LINE_AA)
    if pose is not None:
        points = tuple((x + left, y + top) for x, y in pose.points)
        for start_id, end_id in hand_connections:
            cv2.line(
                frame,
                points[start_id],
                points[end_id],
                config.MP_WHITE,
                2,
                cv2.LINE_AA,
            )

        base_ids = (2, 5, 9, 13, 17)
        for finger_id in pose.raised_fingers:
            tip_id = (4, 8, 12, 16, 20)[finger_id]
            cv2.line(
                frame,
                points[base_ids[finger_id]],
                points[tip_id],
                FINGER_COLORS[finger_id],
                3,
                cv2.LINE_AA,
            )

        for point in points:
            cv2.circle(frame, point, 3, config.MP_JOINT_COLOR, -1, cv2.LINE_AA)
        for finger_id in pose.raised_fingers:
            tip_id = (4, 8, 12, 16, 20)[finger_id]
            tip = points[tip_id]
            cv2.circle(frame, tip, 12, config.MP_WHITE, 2, cv2.LINE_AA)
            cv2.circle(frame, tip, 9, FINGER_COLORS[finger_id], -1, cv2.LINE_AA)

    _draw_mediapipe_hud(frame, finger_count, fps)
    return frame


def _draw_mediapipe_hud(frame: np.ndarray, finger_count: int, fps: float) -> None:
    """Draw a translucent dark top-left panel with the live count and FPS."""
    x = config.HUD_MARGIN
    y = config.HUD_MARGIN
    width = min(config.MP_PANEL_WIDTH, frame.shape[1] - x * 2)
    height = min(config.MP_PANEL_HEIGHT, frame.shape[0] - y * 2)
    panel = frame[y:y + height, x:x + width]
    shade = np.full_like(panel, config.HUD_BACKGROUND)
    cv2.addWeighted(shade, 0.84, panel, 0.16, 0, panel)
    cv2.rectangle(frame, (x, y), (x + width, y + height), config.MP_WHITE, 1, cv2.LINE_AA)
    _draw_text(
        frame,
        "FINGERS COUNTED:",
        (x + 14, y + 29),
        0.56,
        config.HUD_LABEL_COLOR,
    )
    _draw_text(frame, str(finger_count), (x + 14, y + 82), 1.35, config.MP_WHITE)
    _draw_text(frame, f"FPS: {fps:.1f}", (x + 105, y + 78), 0.60, config.MP_WHITE)
    _draw_text(
        frame,
        "q quit   s save   r reset",
        (x + 14, y + height - 10),
        0.40,
        config.HUD_LABEL_COLOR,
    )


def _draw_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
) -> None:
    """Draw readable text with a dark outline for varied backgrounds."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, origin, font, scale, config.COLOR_TEXT_SHADOW, 4, cv2.LINE_AA)
    cv2.putText(frame, text, origin, font, scale, color, 2, cv2.LINE_AA)