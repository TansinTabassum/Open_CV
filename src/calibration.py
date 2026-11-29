"""HSV skin calibration and optional live OpenCV threshold controls."""

from __future__ import annotations

import cv2
import numpy as np

from . import config


class ThresholdController:
    """Own mutable HSV and YCrCb bounds plus their optional trackbars."""

    def __init__(self) -> None:
        """Initialize thresholds from the documented default ranges."""
        self.lower = config.HSV_LOWER_DEFAULT
        self.upper = config.HSV_UPPER_DEFAULT
        self.ycrcb_lower = config.YCRCB_LOWER
        self.ycrcb_upper = config.YCRCB_UPPER
        self.trackbars_enabled = False

    def calibrate(self, roi: np.ndarray) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """Estimate median center-box skin color and apply per-channel tolerances."""
        height, width = roi.shape[:2]
        half_size = config.CALIBRATION_SAMPLE_SIZE // 2
        center_x, center_y = width // 2, height // 2
        sample = roi[
            max(0, center_y - half_size):min(height, center_y + half_size),
            max(0, center_x - half_size):min(width, center_x + half_size),
        ]
        if sample.size == 0:
            raise ValueError("Calibration sample is empty; check the ROI size")

        hsv_sample = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
        median = np.median(hsv_sample.reshape(-1, 3), axis=0).astype(int)
        tolerances = config.CALIBRATION_TOLERANCE
        self.lower = tuple(max(0, int(value) - tolerance) for value, tolerance in zip(median, tolerances))
        self.upper = tuple(
            min(limit, int(value) + tolerance)
            for value, tolerance, limit in zip(
                median,
                tolerances,
                (config.HSV_HUE_MAX, 255, 255),
            )
        )
        ycrcb_sample = cv2.cvtColor(sample, cv2.COLOR_BGR2YCrCb)
        ycrcb_median = np.median(ycrcb_sample.reshape(-1, 3), axis=0).astype(int)
        ycrcb_tolerance = config.YCRCB_CALIBRATION_TOLERANCE
        self.ycrcb_lower = tuple(
            max(0, int(value) - tolerance)
            for value, tolerance in zip(ycrcb_median, ycrcb_tolerance)
        )
        self.ycrcb_upper = tuple(
            min(255, int(value) + tolerance)
            for value, tolerance in zip(ycrcb_median, ycrcb_tolerance)
        )
        if self.trackbars_enabled:
            self._set_trackbar_values()
        return self.lower, self.upper

    def reset(self) -> None:
        """Restore configured defaults without changing trackbar visibility."""
        self.lower = config.HSV_LOWER_DEFAULT
        self.upper = config.HSV_UPPER_DEFAULT
        self.ycrcb_lower = config.YCRCB_LOWER
        self.ycrcb_upper = config.YCRCB_UPPER
        if self.trackbars_enabled:
            self._set_trackbar_values()

    def toggle_trackbars(self) -> bool:
        """Show or hide color-threshold controls and return the resulting state."""
        if self.trackbars_enabled:
            self.trackbars_enabled = False
            try:
                cv2.destroyWindow(config.WINDOW_TRACKBARS)
            except cv2.error:
                pass
            return False

        try:
            cv2.namedWindow(config.WINDOW_TRACKBARS)
            self._create_trackbars()
            self._set_trackbar_values()
        except cv2.error:
            self.trackbars_enabled = False
            try:
                cv2.destroyWindow(config.WINDOW_TRACKBARS)
            except cv2.error:
                pass
            raise
        self.trackbars_enabled = True
        return self.trackbars_enabled

    def read_trackbars(self) -> None:
        """Copy HSV and YCrCb trackbar values into ordered color bounds."""
        if not self.trackbars_enabled:
            return
        lower = [
            cv2.getTrackbarPos(name, config.WINDOW_TRACKBARS)
            for name in ("H min", "S min", "V min", "Y min", "Cr min", "Cb min")
        ]
        upper = [
            cv2.getTrackbarPos(name, config.WINDOW_TRACKBARS)
            for name in ("H max", "S max", "V max", "Y max", "Cr max", "Cb max")
        ]
        ordered_lower = tuple(min(value, high) for value, high in zip(lower, upper))
        ordered_upper = tuple(max(value, low) for value, low in zip(upper, lower))
        self.lower = ordered_lower[:3]
        self.ycrcb_lower = ordered_lower[3:]
        self.upper = ordered_upper[:3]
        self.ycrcb_upper = ordered_upper[3:]

    def _create_trackbars(self) -> None:
        """Create controls for lower and upper HSV and YCrCb bounds."""
        for name, value, maximum in zip(
            (
                "H min", "S min", "V min", "Y min", "Cr min", "Cb min",
                "H max", "S max", "V max", "Y max", "Cr max", "Cb max",
            ),
            (*self.lower, *self.ycrcb_lower, *self.upper, *self.ycrcb_upper),
            (config.HSV_HUE_MAX, 255, 255, 255, 255, 255) * 2,
        ):
            cv2.createTrackbar(name, config.WINDOW_TRACKBARS, value, maximum, lambda _: None)

    def _set_trackbar_values(self) -> None:
        """Synchronize visible controls after calibration or reset."""
        for name, value in zip(
            (
                "H min", "S min", "V min", "Y min", "Cr min", "Cb min",
                "H max", "S max", "V max", "Y max", "Cr max", "Cb max",
            ),
            (*self.lower, *self.ycrcb_lower, *self.upper, *self.ycrcb_upper),
        ):
            cv2.setTrackbarPos(name, config.WINDOW_TRACKBARS, value)