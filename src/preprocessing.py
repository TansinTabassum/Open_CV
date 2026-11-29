"""Blur, color-space skin segmentation, and morphological cleanup."""

from __future__ import annotations

import cv2
import numpy as np

from . import config


def create_skin_mask(
    roi: np.ndarray,
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
    ycrcb_lower: tuple[int, int, int] = config.YCRCB_LOWER,
    ycrcb_upper: tuple[int, int, int] = config.YCRCB_UPPER,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine HSV and YCrCb candidates so either model can preserve a skin pixel."""
    hsv_image = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    ycrcb_image = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    hsv_mask = cv2.inRange(hsv_image, np.array(hsv_lower), np.array(hsv_upper))
    ycrcb_mask = cv2.inRange(
        ycrcb_image,
        np.array(ycrcb_lower),
        np.array(ycrcb_upper),
    )
    combined_mask = cv2.bitwise_or(hsv_mask, ycrcb_mask)
    return hsv_mask, combined_mask


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Remove isolated pixels and fill small holes with elliptical morphology."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (config.MORPH_KERNEL_SIZE, config.MORPH_KERNEL_SIZE),
    )
    opened = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=config.MORPH_OPEN_ITERATIONS,
    )
    closed = cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=config.MORPH_CLOSE_ITERATIONS,
    )
    dilated = cv2.dilate(closed, kernel, iterations=config.MORPH_DILATE_ITERATIONS)
    smoothing_size = config.MASK_SMOOTHING_KERNEL_SIZE
    gaussian_smoothed = cv2.GaussianBlur(
        dilated,
        (smoothing_size, smoothing_size),
        0,
    )
    smoothed = cv2.medianBlur(gaussian_smoothed, smoothing_size)
    _, binary = cv2.threshold(smoothed, 127, 255, cv2.THRESH_BINARY)
    return binary


def preprocess_roi(
    roi: np.ndarray,
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
    ycrcb_lower: tuple[int, int, int] = config.YCRCB_LOWER,
    ycrcb_upper: tuple[int, int, int] = config.YCRCB_UPPER,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the blurred image, raw combined mask, and cleaned mask."""
    kernel_size = config.GAUSSIAN_KERNEL_SIZE
    blurred = cv2.GaussianBlur(roi, (kernel_size, kernel_size), 0)
    _, raw_mask = create_skin_mask(
        blurred,
        hsv_lower,
        hsv_upper,
        ycrcb_lower,
        ycrcb_upper,
    )
    return blurred, raw_mask, clean_mask(raw_mask)