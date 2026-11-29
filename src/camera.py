"""Webcam opening, frame reading, and release with platform fallbacks."""

from __future__ import annotations

import platform
from collections.abc import Iterable

import cv2
import numpy as np

from . import config


class CameraDevice:
    """Manage a webcam while trying common indices and Windows backends."""

    def __init__(self) -> None:
        """Start with no camera resource held."""
        self._capture: cv2.VideoCapture | None = None
        self._pending_frame: np.ndarray | None = None

    def open(self, camera_indexes: Iterable[int] = config.CAMERA_INDEXES) -> None:
        """Open the first available camera and request the configured resolution."""
        backends = [cv2.CAP_ANY]
        if platform.system() == "Windows":
            backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]

        for index in camera_indexes:
            for backend in backends:
                try:
                    capture = cv2.VideoCapture(index, backend)
                except cv2.error:
                    continue
                try:
                    if capture.isOpened():
                        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
                        capture.set(cv2.CAP_PROP_FPS, config.CAMERA_REQUESTED_FPS)
                        success, frame = capture.read()
                        if success and frame is not None:
                            self._capture = capture
                            self._pending_frame = frame
                            return
                except cv2.error:
                    pass
                capture.release()

        raise RuntimeError(
            "No webcam could be opened. Check camera permissions, connect a camera, "
            "or edit CAMERA_INDEXES in src/config.py."
        )

    def read(self) -> np.ndarray:
        """Read one frame, raising a useful error if the stream has failed."""
        if self._capture is None:
            raise RuntimeError("Camera is not open")
        if self._pending_frame is not None:
            frame = self._pending_frame
            self._pending_frame = None
            return frame
        success, frame = self._capture.read()
        if not success or frame is None:
            raise RuntimeError("Webcam frame could not be read")
        return frame

    def release(self) -> None:
        """Release the webcam safely; repeated calls are harmless."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._pending_frame = None


def open_camera() -> CameraDevice:
    """Create and open a webcam device, releasing partial state on failure."""
    camera = CameraDevice()
    try:
        camera.open()
    except Exception:
        camera.release()
        raise
    return camera