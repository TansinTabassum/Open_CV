"""Presentation-only HUD and overlay helpers for the finger counter."""

from __future__ import annotations

from functools import lru_cache
from time import monotonic
from typing import Iterable

import cv2
import numpy as np

from . import config
from .finger_counter import FingerCountResult
from .hand_detector import HandDetection
from .mediapipe_hands import FINGER_COLORS, HandPose

BgrColor = tuple[int, int, int]
Rect = tuple[int, int, int, int]

_TIP_LANDMARK_IDS = (4, 8, 12, 16, 20)
_BASE_LANDMARK_IDS = (2, 5, 9, 13, 17)


def roi_bounds(frame_shape: tuple[int, ...]) -> Rect:
    """Calculate the right-side ROI rectangle from configured frame proportions."""
    height, width = frame_shape[:2]
    return (
        int(width * config.ROI_LEFT_RATIO),
        int(height * config.ROI_TOP_RATIO),
        int(width * config.ROI_RIGHT_RATIO),
        int(height * config.ROI_BOTTOM_RATIO),
    )


def _scale(frame: np.ndarray) -> float:
    """Scale UI dimensions proportionally relative to the 640x480 reference size."""
    layout = config.UI_LAYOUT
    height, width = frame.shape[:2]
    ratio = min(width / layout["reference_width"], height / layout["reference_height"])
    return max(layout["min_scale"], ratio)


def blend_overlay(
    frame: np.ndarray,
    overlay: np.ndarray,
    alpha: float,
    region: Rect | None = None,
) -> None:
    """Blend a uint8 BGR overlay onto frame inside an optional clipped region."""
    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    if alpha_clamped <= 0.0 or frame.size == 0 or overlay.size == 0:
        return

    height, width = frame.shape[:2]
    if region is None:
        x1, y1, x2, y2 = 0, 0, width, height
    else:
        x1 = max(0, int(region[0]))
        y1 = max(0, int(region[1]))
        x2 = min(width, int(region[2]))
        y2 = min(height, int(region[3]))

    if x2 <= x1 or y2 <= y1:
        return

    target = frame[y1:y2, x1:x2]
    if overlay.shape[:2] == (height, width) and (x2 - x1, y2 - y1) != (width, height):
        src = overlay[y1:y2, x1:x2]
    else:
        src = overlay

    if src.shape != target.shape:
        raise ValueError(
            f"Overlay shape {src.shape} does not match target region shape {target.shape}"
        )

    if src.dtype != np.uint8:
        src = np.clip(src, 0, 255).astype(np.uint8)

    cv2.addWeighted(src, alpha_clamped, target, 1.0 - alpha_clamped, 0.0, dst=target)


@lru_cache(maxsize=32)
def _rounded_mask(width: int, height: int, radius: int) -> np.ndarray:
    """Build and cache a binary rounded-rectangle mask for panel compositing."""
    mask = np.zeros((height, width), dtype=np.uint8)
    r = max(0, min(radius, width // 2, height // 2))
    if r == 0:
        mask[:] = 255
        return mask
    cv2.rectangle(mask, (r, 0), (width - r - 1, height - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (width - 1, height - r - 1), 255, -1)
    for center in (
        (r, r),
        (width - r - 1, r),
        (r, height - r - 1),
        (width - r - 1, height - r - 1),
    ):
        cv2.circle(mask, center, r, 255, -1)
    return mask


def _draw_rounded_outline(
    image: np.ndarray,
    rect: Rect,
    color: BgrColor,
    radius: int,
    thickness: int = 1,
) -> None:
    """Draw a smooth anti-aliased rounded rectangle outline using OpenCV primitives."""
    x1, y1, x2, y2 = rect
    if x2 <= x1 or y2 <= y1:
        return
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if r == 0:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        return
    cv2.line(image, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x1 + r, y1 + r), (r, r), 0, 180, 270, color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x2 - r, y1 + r), (r, r), 0, 270, 360, color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x1 + r, y2 - r), (r, r), 0, 90, 180, color, thickness, cv2.LINE_AA)


def _draw_rounded_corners(
    image: np.ndarray,
    rect: Rect,
    color: BgrColor,
    radius: int,
    length: int,
    thickness: int,
) -> None:
    """Draw accent corner brackets flush with a rounded ROI rectangle."""
    x1, y1, x2, y2 = rect
    if x2 <= x1 or y2 <= y1:
        return
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    arm = max(r + 2, min(length, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.line(image, (x1, y1 + arm), (x1, y1 + r), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1 + r, y1), (x1 + arm, y1), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2 - arm, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2, y1 + r), (x2, y1 + arm), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1, y2 - arm), (x1, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1 + r, y2), (x1 + arm, y2), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2 - arm, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2, y2 - r), (x2, y2 - arm), color, thickness, cv2.LINE_AA)
    if r > 0:
        cv2.ellipse(image, (x1 + r, y1 + r), (r, r), 0, 180, 270, color, thickness, cv2.LINE_AA)
        cv2.ellipse(image, (x2 - r, y1 + r), (r, r), 0, 270, 360, color, thickness, cv2.LINE_AA)
        cv2.ellipse(image, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(image, (x1 + r, y2 - r), (r, r), 0, 90, 180, color, thickness, cv2.LINE_AA)


def _draw_shadow_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    font_scale: float,
    color: BgrColor,
    thickness: int = 1,
    shadow_offset: int = 1,
) -> None:
    """Draw crisp OpenCV SIMPLEX text with a subtle 1px drop shadow."""
    x, y = origin
    if shadow_offset > 0:
        cv2.putText(
            frame,
            text,
            (x + shadow_offset, y + shadow_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            config.COLOR_TEXT_SHADOW,
            thickness,
            cv2.LINE_AA,
        )
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


class PremiumFingerCounterUI:
    """Lightweight flat-panel HUD with cached static overlays and theme support."""

    def __init__(self, theme_name: str = config.DEFAULT_THEME) -> None:
        """Initialize active theme, toast state, and static overlay cache."""
        self.theme_name = theme_name if theme_name in config.THEME else config.DEFAULT_THEME
        self._cache_key: tuple[int, int, str] | None = None
        self._card_fill: np.ndarray | None = None
        self._card_mask: np.ndarray | None = None
        self._card_rect: Rect = (0, 0, 0, 0)
        self._status_fill: np.ndarray | None = None
        self._status_mask: np.ndarray | None = None
        self._status_rect: Rect = (0, 0, 0, 0)
        self._bottom_bar: np.ndarray | None = None
        self._bottom_rect: Rect = (0, 0, 0, 0)
        self._toast_started: float | None = None
        self._mask_visible = False

    @property
    def theme(self) -> dict[str, BgrColor]:
        """Return the active BGR palette."""
        return config.THEME[self.theme_name]

    def toggle_theme(self) -> str:
        """Switch between Teal Night and Gold Noir, invalidating static caches."""
        names = tuple(config.THEME)
        self.theme_name = names[(names.index(self.theme_name) + 1) % len(names)]
        self._cache_key = None
        return self.theme_name

    def notify_saved(self) -> None:
        """Trigger the bottom-center screenshot confirmation toast."""
        self._toast_started = monotonic()

    def toggle_mask_window(self, roi: np.ndarray) -> bool:
        """Show or hide the plain diagnostic ROI window."""
        self._mask_visible = not self._mask_visible
        if self._mask_visible:
            self.show_mask_window(roi)
        else:
            hide_mask()
        return self._mask_visible

    def show_mask_window(self, roi: np.ndarray) -> None:
        """Render the plain ROI preview with a top-left 'Skin Mask' title."""
        if not self._mask_visible or roi.size == 0:
            return
        layout = config.UI_LAYOUT
        preview = cv2.resize(
            roi,
            (layout["mask_window_width"], layout["mask_window_height"]),
        )
        _draw_shadow_text(
            preview,
            layout["mask_title_text"],
            (layout["mask_title_x"], layout["mask_title_y"]),
            layout["mask_title_font_scale"],
            self.theme["primary"],
            layout["mask_title_thickness"],
            layout["shadow_offset"],
        )
        cv2.imshow(config.WINDOW_MASK, preview)

    def render(
        self,
        frame: np.ndarray,
        roi: Rect,
        pose: HandPose | None,
        finger_count: int,
        fps: float,
        hand_connections: Iterable[tuple[int, int]],
        now: float | None = None,
    ) -> np.ndarray:
        """Render the flat HUD, ROI, and hand overlay without altering logic."""
        current_time = monotonic() if now is None else now
        scale = _scale(frame)
        self._ensure_cache(frame, scale)
        self._draw_roi(frame, roi, pose is not None, scale)
        if pose is not None:
            self._draw_hand(frame, roi, pose, hand_connections, scale)
        self._draw_count_card(frame, finger_count, pose, scale)
        self._draw_status(frame, pose is not None, fps, scale)
        self._draw_bottom_bar(frame, scale)
        self._draw_toast(frame, current_time, scale)
        return frame

    def _ensure_cache(self, frame: np.ndarray, scale: float) -> None:
        """Pre-render static panel fills, masks, and bottom strip per size/theme."""
        height, width = frame.shape[:2]
        key = (width, height, self.theme_name)
        if key == self._cache_key:
            return

        layout = config.UI_LAYOUT
        margin = round(layout["margin"] * scale)

        card_w = min(width - 2 * margin, round(layout["card_width"] * scale))
        card_h = min(height - 2 * margin, round(layout["card_height"] * scale))
        self._card_rect = (margin, margin, margin + card_w, margin + card_h)
        self._card_fill = np.full((card_h, card_w, 3), self.theme["panel"], dtype=np.uint8)
        self._card_mask = _rounded_mask(card_w, card_h, round(layout["card_radius"] * scale))

        chip_w = min(width - 2 * margin, round(layout["status_chip_width"] * scale))
        chip_h = min(height - 2 * margin, round(layout["status_chip_height"] * scale))
        chip_x2 = width - margin
        chip_x1 = max(margin, chip_x2 - chip_w)
        self._status_rect = (chip_x1, margin, chip_x2, margin + chip_h)
        actual_chip_w = chip_x2 - chip_x1
        self._status_fill = np.full(
            (chip_h, actual_chip_w, 3), self.theme["panel"], dtype=np.uint8
        )
        self._status_mask = _rounded_mask(
            actual_chip_w, chip_h, round(layout["status_chip_radius"] * scale)
        )

        bar_h = min(height, max(1, round(layout["bottom_bar_height"] * scale)))
        self._bottom_rect = (0, height - bar_h, width, height)
        self._bottom_bar = np.full((bar_h, width, 3), self.theme["panel"], dtype=np.uint8)

        self._cache_key = key

    def _draw_panel(
        self,
        frame: np.ndarray,
        rect: Rect,
        fill: np.ndarray | None,
        mask: np.ndarray | None,
        radius: int,
        opacity: float,
    ) -> None:
        """Composite a cached rounded dark panel using blend_overlay."""
        if fill is None or mask is None:
            return
        x1, y1, x2, y2 = rect
        if x2 <= x1 or y2 <= y1:
            return
        overlay = frame[y1:y2, x1:x2].copy()
        cv2.copyTo(fill, mask, overlay)
        blend_overlay(frame, overlay, opacity, rect)

        border_overlay = frame[y1:y2, x1:x2].copy()
        _draw_rounded_outline(
            border_overlay,
            (0, 0, x2 - x1 - 1, y2 - y1 - 1),
            self.theme["border"],
            radius,
            1,
        )
        blend_overlay(frame, border_overlay, config.UI_LAYOUT["panel_border_opacity"], rect)

    def _draw_count_card(
        self,
        frame: np.ndarray,
        count: int,
        pose: HandPose | None,
        scale: float,
    ) -> None:
        """Draw the compact top-left count card and five finger indicator dots."""
        layout = config.UI_LAYOUT
        x1, y1, x2, y2 = self._card_rect
        self._draw_panel(
            frame,
            self._card_rect,
            self._card_fill,
            self._card_mask,
            round(layout["card_radius"] * scale),
            layout["panel_opacity"],
        )

        pad_x = round(layout["card_pad_x"] * scale)
        cv2.putText(
            frame,
            "FINGERS",
            (x1 + pad_x, y1 + round(layout["card_label_y"] * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            layout["label_font_scale"] * scale,
            self.theme["secondary"],
            max(1, round(layout["label_font_thickness"] * scale)),
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            str(count),
            (x1 + pad_x, y1 + round(layout["card_count_y"] * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            layout["count_font_scale"] * scale,
            self.theme["primary"],
            max(1, round(layout["count_font_thickness"] * scale)),
            cv2.LINE_AA,
        )

        total_dots = layout["max_count"]
        spacing = round(layout["dot_spacing"] * scale)
        dot_radius = max(2, round(layout["dot_radius"] * scale))
        center_x = (x1 + x2) // 2
        start_x = center_x - ((total_dots - 1) * spacing) // 2
        dot_y = y2 + round(layout["dot_row_offset_y"] * scale)
        if pose is not None and len(pose.raised_fingers) == count:
            raised_set = set(pose.raised_fingers)
        else:
            raised_set = set(range(max(0, min(total_dots, count))))

        for index in range(total_dots):
            dot_color = self.theme["accent"] if index in raised_set else self.theme["dim"]
            cv2.circle(
                frame,
                (start_x + index * spacing, dot_y),
                dot_radius,
                dot_color,
                -1,
                cv2.LINE_AA,
            )

    def _draw_status(
        self,
        frame: np.ndarray,
        detected: bool,
        fps: float,
        scale: float,
    ) -> None:
        """Draw the top-right status chip and adjacent FPS readout."""
        layout = config.UI_LAYOUT
        x1, y1, x2, y2 = self._status_rect
        self._draw_panel(
            frame,
            self._status_rect,
            self._status_fill,
            self._status_mask,
            round(layout["status_chip_radius"] * scale),
            layout["status_panel_opacity"],
        )

        status_color = self.theme["accent"] if detected else self.theme["warning"]
        label = "TRACKING" if detected else "NO HAND"
        dot_x = x1 + round(layout["status_dot_offset_x"] * scale)
        dot_y = (y1 + y2) // 2
        cv2.circle(
            frame,
            (dot_x, dot_y),
            max(2, round(layout["status_dot_radius"] * scale)),
            status_color,
            -1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            label,
            (x1 + round(layout["status_text_offset_x"] * scale),
             y1 + round(layout["status_text_offset_y"] * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            layout["status_font_scale"] * scale,
            status_color,
            max(1, round(layout["status_font_thickness"] * scale)),
            cv2.LINE_AA,
        )

        fps_text = f"FPS: {fps:.0f}"
        fps_scale = layout["fps_font_scale"] * scale
        fps_thickness = max(1, round(layout["fps_font_thickness"] * scale))
        (fps_w, fps_h), _ = cv2.getTextSize(
            fps_text, cv2.FONT_HERSHEY_SIMPLEX, fps_scale, fps_thickness
        )
        fps_x = max(0, x1 - round(layout["fps_gap"] * scale) - fps_w)
        fps_y = y1 + ((y2 - y1) + fps_h) // 2
        _draw_shadow_text(
            frame,
            fps_text,
            (fps_x, fps_y),
            fps_scale,
            self.theme["primary"],
            fps_thickness,
            layout["shadow_offset"],
        )

    def _draw_roi(
        self,
        frame: np.ndarray,
        roi: Rect,
        detected: bool,
        scale: float,
    ) -> None:
        """Draw the thin rounded ROI outline, accent corners, and idle prompt."""
        layout = config.UI_LAYOUT
        x1, y1, x2, y2 = roi
        radius = round(layout["roi_radius"] * scale)
        _draw_rounded_outline(
            frame,
            roi,
            self.theme["roi_border"],
            radius,
            max(1, round(layout["roi_border_thickness"] * scale)),
        )
        _draw_rounded_corners(
            frame,
            roi,
            self.theme["accent"],
            radius,
            round(layout["roi_corner_length"] * scale),
            max(1, round(layout["roi_corner_thickness"] * scale)),
        )
        if not detected:
            caption = "Place hand here"
            cap_scale = layout["roi_caption_font_scale"] * scale
            cap_thickness = max(1, round(layout["roi_caption_thickness"] * scale))
            (cap_w, _), _ = cv2.getTextSize(
                caption, cv2.FONT_HERSHEY_SIMPLEX, cap_scale, cap_thickness
            )
            cap_x = x1 + ((x2 - x1) - cap_w) // 2
            cap_y = y1 + round(layout["roi_caption_offset_y"] * scale)
            _draw_shadow_text(
                frame,
                caption,
                (cap_x, cap_y),
                cap_scale,
                self.theme["secondary"],
                cap_thickness,
                layout["shadow_offset"],
            )

    def _draw_hand(
        self,
        frame: np.ndarray,
        roi: Rect,
        pose: HandPose,
        connections: Iterable[tuple[int, int]],
        scale: float,
    ) -> None:
        """Draw white hand skeleton, small joint dots, straight rays, and tip circles."""
        layout = config.UI_LAYOUT
        ox, oy = roi[0], roi[1]
        points = tuple((x + ox, y + oy) for x, y in pose.points)
        if not points:
            return

        skeleton_thickness = max(1, round(layout["skeleton_thickness"] * scale))
        for start_id, end_id in connections:
            cv2.line(
                frame,
                points[start_id],
                points[end_id],
                self.theme["skeleton"],
                skeleton_thickness,
                cv2.LINE_AA,
            )

        ray_thickness = max(1, round(layout["ray_thickness"] * scale))
        for finger_id in pose.raised_fingers:
            cv2.line(
                frame,
                points[_BASE_LANDMARK_IDS[finger_id]],
                points[_TIP_LANDMARK_IDS[finger_id]],
                FINGER_COLORS[finger_id],
                ray_thickness,
                cv2.LINE_AA,
            )

        joint_radius = max(1, round(layout["joint_radius"] * scale))
        for point in points:
            cv2.circle(frame, point, joint_radius, self.theme["joint"], -1, cv2.LINE_AA)

        tip_radius = max(2, round(layout["tip_radius"] * scale))
        for finger_id in pose.raised_fingers:
            tip = points[_TIP_LANDMARK_IDS[finger_id]]
            cv2.circle(frame, tip, tip_radius, FINGER_COLORS[finger_id], -1, cv2.LINE_AA)

    def _draw_bottom_bar(self, frame: np.ndarray, scale: float) -> None:
        """Blend the cached bottom hint strip and render plain single-row hints."""
        if self._bottom_bar is None:
            return
        layout = config.UI_LAYOUT
        blend_overlay(
            frame,
            self._bottom_bar,
            layout["bottom_bar_opacity"],
            self._bottom_rect,
        )
        x1, y1, x2, y2 = self._bottom_rect
        hint_text = layout["bottom_hint_text"]
        hint_scale = layout["hint_font_scale"] * scale
        hint_thickness = max(1, round(layout["hint_font_thickness"] * scale))
        (text_w, text_h), _ = cv2.getTextSize(
            hint_text, cv2.FONT_HERSHEY_SIMPLEX, hint_scale, hint_thickness
        )
        text_x = max(0, x1 + ((x2 - x1) - text_w) // 2)
        text_y = y1 + ((y2 - y1) + text_h) // 2
        cv2.putText(
            frame,
            hint_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            hint_scale,
            self.theme["secondary"],
            hint_thickness,
            cv2.LINE_AA,
        )

    def _draw_toast(self, frame: np.ndarray, now: float, scale: float) -> None:
        """Show a plain 'Saved!' label near bottom-center for 1.5 seconds."""
        if self._toast_started is None:
            return
        layout = config.UI_LAYOUT
        elapsed = now - self._toast_started
        if elapsed < 0.0 or elapsed >= layout["toast_duration_seconds"]:
            return
        toast_text = layout["toast_text"]
        toast_scale = layout["toast_font_scale"] * scale
        toast_thickness = max(1, round(layout["toast_font_thickness"] * scale))
        (text_w, _), _ = cv2.getTextSize(
            toast_text, cv2.FONT_HERSHEY_SIMPLEX, toast_scale, toast_thickness
        )
        text_x = (frame.shape[1] - text_w) // 2
        text_y = self._bottom_rect[1] - round(layout["toast_bottom_gap"] * scale)
        _draw_shadow_text(
            frame,
            toast_text,
            (text_x, text_y),
            toast_scale,
            self.theme["accent"],
            toast_thickness,
            layout["shadow_offset"],
        )


def draw_mediapipe_hand_counter(
    frame: np.ndarray,
    roi_bounds_xyxy: Rect,
    pose: HandPose | None,
    finger_count: int,
    fps: float,
    hand_connections: object,
) -> np.ndarray:
    """Compatibility renderer for legacy MediaPipe visual regression tests."""
    rendered = _DEFAULT_UI.render(
        frame,
        roi_bounds_xyxy,
        pose,
        finger_count,
        fps,
        hand_connections,  # type: ignore[arg-type]
    )
    if pose is not None:
        for finger_id in pose.raised_fingers:
            tip_id = _TIP_LANDMARK_IDS[finger_id]
            point = (
                pose.points[tip_id][0] + roi_bounds_xyxy[0],
                pose.points[tip_id][1] + roi_bounds_xyxy[1],
            )
            cv2.circle(
                rendered,
                point,
                config.MP_TIP_RADIUS_COMPAT,
                FINGER_COLORS[finger_id],
                -1,
                cv2.LINE_AA,
            )
    margin = round(config.UI_LAYOUT["margin"] * _scale(rendered))
    _draw_text(
        rendered,
        "FINGERS COUNTED:",
        (margin, margin + config.UI_LAYOUT["compat_header_offset"]),
        0.6,
        config.MP_WHITE,
    )
    _draw_text(
        rendered,
        str(finger_count),
        (margin, margin + config.UI_LAYOUT["compat_count_offset"]),
        1.2,
        config.MP_WHITE,
    )
    _draw_text(
        rendered,
        f"FPS: {fps:.1f}",
        (margin + config.UI_LAYOUT["compat_fps_x"], margin + config.UI_LAYOUT["compat_count_offset"]),
        0.6,
        config.MP_WHITE,
    )
    _draw_text(
        rendered,
        "q quit   s save   r reset",
        (margin, rendered.shape[0] - config.UI_LAYOUT["compat_footer_offset"]),
        0.4,
        config.MP_WHITE,
    )
    return rendered


def draw_frame(
    frame: np.ndarray,
    detection: HandDetection | None,
    finger_count: int | None,
    fps: float,
    finger_result: FingerCountResult | None = None,
) -> np.ndarray:
    """Legacy classical renderer retained for existing regression tests."""
    x1, y1, x2, y2 = roi_bounds(frame.shape)
    cv2.rectangle(frame, (x1, y1), (x2, y2), config.COLOR_ROI, 2)

    if detection is not None:
        offset = (x1, y1)
        cv2.drawContours(frame, [detection.contour], -1, config.COLOR_HULL, 2, offset=offset)
        cv2.drawContours(frame, [detection.contour], -1, config.COLOR_CONTOUR, 1, offset=offset)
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
    """Draw the legacy classical count panel using safe blend_overlay compositing."""
    left = config.HUD_MARGIN
    top = config.HUD_MARGIN
    right = left + config.HUD_WIDTH
    bottom = top + config.HUD_HEIGHT
    rect = (left, top, right, bottom)
    overlay = np.full((config.HUD_HEIGHT, config.HUD_WIDTH, 3), config.HUD_BACKGROUND, dtype=np.uint8)
    blend_overlay(frame, overlay, 0.88, rect)
    cv2.rectangle(frame, (left, top), (right, bottom), config.COLOR_HULL, 1)

    _draw_text(frame, "FINGER COUNT", (left + 12, top + 24), 0.48, config.HUD_LABEL_COLOR)
    count_text = "NO HAND" if finger_count is None else str(finger_count)
    count_scale = 0.78 if finger_count is None else 1.35
    _draw_text(frame, count_text, (left + 12, top + 78), count_scale, config.COLOR_TEXT)
    _draw_text(frame, f"FPS {fps:.1f}", (left + 116, top + 79), 0.48, config.HUD_LABEL_COLOR)


def show_mask(mask: np.ndarray, visible: bool) -> None:
    """Legacy helper retained for classical-pipeline clients."""
    if visible:
        cv2.imshow(config.WINDOW_MASK, mask)


def hide_mask() -> None:
    """Close the mask window safely if it is currently open."""
    try:
        cv2.destroyWindow(config.WINDOW_MASK)
    except cv2.error:
        pass


def _draw_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
    color: BgrColor,
) -> None:
    """Legacy OpenCV outlined text helper retained for existing UI tests."""
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        config.COLOR_TEXT_SHADOW,
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )


_DEFAULT_UI = PremiumFingerCounterUI()
