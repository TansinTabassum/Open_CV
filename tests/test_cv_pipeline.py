"""Synthetic tests for the camera-independent OpenCV pipeline stages."""

import cv2
import numpy as np
import pytest
from unittest.mock import patch

from src import config
from src.calibration import ThresholdController
from src.camera import CameraDevice
from src.finger_counter import count_fingers
from src.hand_detector import detect_hand, fill_mask_holes
from src.preprocessing import clean_mask, create_skin_mask
from src.ui import show_mask
from src.utils import fit_frame


def test_windows_camera_prefers_media_foundation_and_requests_fps() -> None:
    attempted_backends: list[int] = []
    opened_captures = []

    class FakeCapture:
        """Record camera settings and simulate DirectShow fallback."""

        def __init__(self, backend: int) -> None:
            self.backend = backend
            self.settings: dict[int, float] = {}
            self.released = False
            opened_captures.append(self)

        def isOpened(self) -> bool:
            return self.backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW)

        def set(self, property_id: int, value: float) -> bool:
            self.settings[property_id] = value
            return True

        def release(self) -> None:
            self.released = True

        def read(self):
            return self.backend == cv2.CAP_DSHOW, np.zeros((480, 640, 3), dtype=np.uint8)

    def create_capture(index: int, backend: int) -> FakeCapture:
        attempted_backends.append(backend)
        return FakeCapture(backend)

    with patch("src.camera.platform.system", return_value="Windows"):
        with patch("src.camera.cv2.VideoCapture", side_effect=create_capture):
            camera = CameraDevice()
            camera.open((0,))

    assert attempted_backends == [cv2.CAP_MSMF, cv2.CAP_DSHOW]
    assert opened_captures[0].settings[cv2.CAP_PROP_FRAME_WIDTH] == config.FRAME_WIDTH
    assert opened_captures[0].settings[cv2.CAP_PROP_FRAME_HEIGHT] == config.FRAME_HEIGHT
    assert opened_captures[0].settings[cv2.CAP_PROP_FPS] == config.CAMERA_REQUESTED_FPS
    assert opened_captures[0].released
    assert camera.read().shape == (480, 640, 3)
    camera.release()


def test_camera_continues_after_backend_constructor_error() -> None:
    attempts: list[tuple[int, int]] = []

    class WorkingCapture:
        """Simulate a later backend that opens and returns an initial frame."""

        def isOpened(self) -> bool:
            return True

        def set(self, property_id: int, value: float) -> bool:
            return True

        def read(self):
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def release(self) -> None:
            return None

    def create_capture(index: int, backend: int):
        attempts.append((index, backend))
        if backend == cv2.CAP_MSMF:
            raise cv2.error("backend constructor failed")
        return WorkingCapture()

    with patch("src.camera.platform.system", return_value="Windows"):
        with patch("src.camera.cv2.VideoCapture", side_effect=create_capture):
            camera = CameraDevice()
            camera.open((0,))

    assert attempts[:2] == [(0, cv2.CAP_MSMF), (0, cv2.CAP_DSHOW)]
    assert camera.read().shape == (480, 640, 3)
    camera.release()


def test_skin_mask_accepts_skin_tone_and_rejects_blue_background() -> None:
    roi = np.empty((20, 40, 3), dtype=np.uint8)
    roi[:, :20] = (80, 120, 180)
    roi[:, 20:] = (180, 80, 40)

    hsv_mask, combined_mask = create_skin_mask(roi, (0, 20, 70), (25, 255, 255))

    assert hsv_mask[10, 10] == 255
    assert combined_mask[10, 10] == 255
    assert combined_mask[10, 30] == 0


def test_skin_mask_preserves_pixels_supported_by_either_color_space() -> None:
    roi = np.array([[(60, 70, 190), (90, 180, 180)]], dtype=np.uint8)

    hsv_mask, combined_mask = create_skin_mask(
        roi,
        (0, 20, 70),
        (25, 255, 255),
    )

    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    ycrcb_mask = cv2.inRange(
        ycrcb,
        np.array(config.YCRCB_LOWER),
        np.array(config.YCRCB_UPPER),
    )
    assert hsv_mask[0, 0] == 255 and ycrcb_mask[0, 0] == 0
    assert hsv_mask[0, 1] == 0 and ycrcb_mask[0, 1] == 255
    assert np.all(combined_mask == 255)


def test_ycrcb_only_candidate_can_be_removed_with_ycrcb_bounds() -> None:
    pixel = np.array([[(90, 180, 180)]], dtype=np.uint8)
    _, default_mask = create_skin_mask(pixel, (0, 20, 70), (25, 255, 255))
    _, tuned_mask = create_skin_mask(
        pixel,
        (0, 20, 70),
        (25, 255, 255),
        (255, 255, 255),
        (255, 255, 255),
    )

    assert default_mask[0, 0] == 255
    assert tuned_mask[0, 0] == 0


def test_calibration_updates_and_reset_restores_both_color_spaces() -> None:
    controller = ThresholdController()
    sample = np.full((40, 40, 3), (90, 180, 180), dtype=np.uint8)

    controller.calibrate(sample)

    ycrcb_pixel = cv2.cvtColor(sample[0:1, 0:1], cv2.COLOR_BGR2YCrCb)[0, 0]
    assert all(low <= value <= high for low, value, high in zip(
        controller.ycrcb_lower, ycrcb_pixel, controller.ycrcb_upper
    ))
    assert controller.ycrcb_lower != config.YCRCB_LOWER

    controller.reset()

    assert controller.lower == config.HSV_LOWER_DEFAULT
    assert controller.upper == config.HSV_UPPER_DEFAULT
    assert controller.ycrcb_lower == config.YCRCB_LOWER
    assert controller.ycrcb_upper == config.YCRCB_UPPER


def test_trackbars_update_ycrcb_bounds() -> None:
    controller = ThresholdController()
    controller.trackbars_enabled = True
    values = iter((0, 20, 70, 200, 140, 110, 25, 255, 255, 255, 200, 150))

    with patch("src.calibration.cv2.getTrackbarPos", side_effect=lambda *_: next(values)):
        controller.read_trackbars()

    assert controller.lower == (0, 20, 70)
    assert controller.upper == (25, 255, 255)
    assert controller.ycrcb_lower == (200, 140, 110)
    assert controller.ycrcb_upper == (255, 200, 150)


def test_trackbar_window_failure_rolls_back_enabled_state() -> None:
    controller = ThresholdController()
    with patch("src.calibration.cv2.namedWindow", side_effect=cv2.error("no display")):
        with pytest.raises(cv2.error):
            controller.toggle_trackbars()

    assert not controller.trackbars_enabled


def test_morphology_removes_isolated_pixel_and_keeps_large_region() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (20, 20), (80, 80), 255, -1)
    mask[5, 5] = 255

    cleaned = clean_mask(mask)

    assert cleaned[5, 5] == 0
    assert cleaned[50, 50] == 255


def test_detector_reports_no_hand_for_empty_mask() -> None:
    assert detect_hand(np.zeros((120, 160), dtype=np.uint8)) is None


def test_flood_fill_removes_enclosed_holes_but_preserves_outer_background() -> None:
    mask = np.zeros((80, 80), dtype=np.uint8)
    cv2.rectangle(mask, (10, 10), (70, 70), 255, -1)
    cv2.circle(mask, (40, 40), 12, 0, -1)

    filled = fill_mask_holes(mask)

    assert filled[40, 40] == 255
    assert filled[0, 0] == 0
    assert filled[5, 40] == 0


def test_fit_frame_preserves_geometry_and_target_dimensions() -> None:
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.circle(frame, (160, 90), 30, (255, 255, 255), -1)

    fitted = fit_frame(frame, 640, 480)

    assert fitted.shape == (480, 640, 3)
    bright = cv2.inRange(fitted, np.array((200, 200, 200)), np.array((255, 255, 255)))
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, width, height = cv2.boundingRect(max(contours, key=cv2.contourArea))
    assert abs(width - height) <= 2
    assert y > 0


def test_hidden_mask_does_not_destroy_window_each_frame() -> None:
    with patch("src.ui.cv2.destroyWindow") as destroy_window:
        show_mask(np.zeros((12, 12), dtype=np.uint8), False)

    destroy_window.assert_not_called()


def test_synthetic_compact_contour_reaches_fist_heuristic() -> None:
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (50, 45), (150, 155), 255, -1)

    detection = detect_hand(mask)

    assert detection is not None
    result = count_fingers(
        detection.defects,
        detection.contour_area,
        detection.hull_area,
        detection.bounding_box,
        detection.topmost_y,
        detection.centroid_y,
    )
    assert result.fingers == 0