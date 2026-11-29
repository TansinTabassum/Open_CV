"""Small timing, geometry, and screenshot helpers."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from math import hypot
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from . import config


class FPSCounter:
    """Estimate a stable frames-per-second value over a short time window."""

    def __init__(self, window_size: int = config.FPS_SMOOTHING_WINDOW) -> None:
        """Prepare a rolling history of frame timestamps."""
        self._timestamps: deque[float] = deque(maxlen=max(2, window_size))

    def update(self) -> float:
        """Record the current frame and return the rolling FPS estimate."""
        self._timestamps.append(perf_counter())
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0


def distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    """Return Euclidean distance between two image points."""
    return hypot(first[0] - second[0], first[1] - second[1])


def fit_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a frame into a fixed canvas without distorting its aspect ratio."""
    if frame.ndim not in (2, 3) or frame.shape[0] == 0 or frame.shape[1] == 0:
        raise ValueError("frame must be a non-empty image")
    if width < 1 or height < 1:
        raise ValueError("target dimensions must be positive")

    source_height, source_width = frame.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=interpolation)

    if frame.ndim == 2:
        canvas = np.zeros((height, width), dtype=frame.dtype)
    else:
        canvas = np.zeros((height, width, frame.shape[2]), dtype=frame.dtype)
    offset_x = (width - resized_width) // 2
    offset_y = (height - resized_height) // 2
    canvas[offset_y:offset_y + resized_height, offset_x:offset_x + resized_width] = resized
    return canvas


def save_screenshot(frame: np.ndarray, directory: str | Path = config.SCREENSHOT_DIRECTORY) -> Path:
    """Save a frame using a timestamped PNG name and return its path."""
    output_directory = Path(directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = output_directory / f"finger_count_{timestamp}.png"
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Could not save screenshot to {path}")
    return path