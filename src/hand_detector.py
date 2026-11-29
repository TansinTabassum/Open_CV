"""Largest-contour extraction, convex hulls, and defect geometry."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from .finger_counter import DefectGeometry, Point


@dataclass(frozen=True)
class HandDetection:
    """OpenCV shapes plus primitive features consumed by the counter and UI."""

    contour: np.ndarray
    hull: np.ndarray
    defects: tuple[DefectGeometry, ...]
    tip_points: tuple[Point, ...]
    contour_area: float
    hull_area: float
    bounding_box: tuple[int, int, int, int]
    centroid_x: float
    topmost_y: int
    centroid_y: float


def _point(point: np.ndarray) -> Point:
    """Convert an OpenCV point array into an integer coordinate pair."""
    return int(point[0][0]), int(point[0][1])


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed background regions without closing open finger valleys."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood_filled = padded.copy()
    flood_fill_mask = np.zeros(
        (padded.shape[0] + 2, padded.shape[1] + 2),
        dtype=np.uint8,
    )
    cv2.floodFill(flood_filled, flood_fill_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood_filled)
    filled = cv2.bitwise_or(padded, holes)
    return filled[1:-1, 1:-1]


def _estimate_tips(
    mask: np.ndarray,
    contour: np.ndarray,
    bounding_box: tuple[int, int, int, int],
) -> tuple[Point, ...]:
    """Find separated prominent peaks in the filled contour's upper silhouette."""
    x, y, width, height = bounding_box
    component = np.zeros_like(mask)
    cv2.drawContours(component, [contour], -1, 255, cv2.FILLED)
    hand_region = component[y:y + height, x:x + width]

    foreground = hand_region > 0
    occupied_columns = np.any(foreground, axis=0)
    first_rows = np.argmax(foreground, axis=0)
    profile = np.where(occupied_columns, first_rows, height).astype(np.float32)
    known_columns = np.flatnonzero(occupied_columns)
    if known_columns.size < 3:
        return ()
    profile = np.interp(np.arange(width), known_columns, profile[known_columns])
    smoothing_size = config.FINGERTIP_PROFILE_SMOOTHING
    smoothing_kernel = np.ones(smoothing_size, dtype=np.float32) / smoothing_size
    smoothed = np.convolve(profile, smoothing_kernel, mode="same")

    separation = max(
        config.FINGERTIP_MIN_SEPARATION_PIXELS,
        int(width * config.FINGERTIP_MIN_SEPARATION_RATIO),
    )
    search_radius = max(
        separation * 2,
        int(width * config.FINGERTIP_SEARCH_RADIUS_RATIO),
    )
    minimum_prominence = height * config.FINGERTIP_MIN_PROMINENCE_RATIO
    candidates: list[tuple[float, int, float]] = []
    index = 1
    while index < width - 1:
        if smoothed[index] <= smoothed[index - 1] and smoothed[index] <= smoothed[index + 1]:
            plateau_end = index
            while (
                plateau_end + 1 < width
                and abs(smoothed[plateau_end + 1] - smoothed[index])
                <= config.FINGERTIP_PLATEAU_TOLERANCE
            ):
                plateau_end += 1
            peak_x = (index + plateau_end) // 2
            left_start = max(0, peak_x - search_radius)
            right_end = min(width, peak_x + search_radius + 1)
            left_prominence = float(np.max(smoothed[left_start:peak_x])) - float(smoothed[peak_x])
            right_prominence = float(np.max(smoothed[peak_x + 1:right_end])) - float(smoothed[peak_x])
            prominence = min(left_prominence, right_prominence)
            upper_tip = profile[peak_x] <= height * config.FINGERTIP_MAX_Y_RATIO
            cap_level = profile[peak_x] + max(3.0, height * 0.06)
            cap_left = peak_x
            while cap_left > 0 and profile[cap_left - 1] <= cap_level:
                cap_left -= 1
            cap_right = peak_x
            while cap_right + 1 < width and profile[cap_right + 1] <= cap_level:
                cap_right += 1
            narrow_cap = cap_right - cap_left + 1 <= height * config.FINGERTIP_MAX_CAP_WIDTH_RATIO
            if prominence >= minimum_prominence and upper_tip and narrow_cap:
                candidates.append((prominence, peak_x, float(profile[peak_x])))
            index = plateau_end + 1
        else:
            index += 1

    selected: list[tuple[int, float]] = []
    for _, peak_x, peak_y in sorted(candidates, reverse=True):
        if all(abs(peak_x - existing_x) >= separation for existing_x, _ in selected):
            selected.append((peak_x, peak_y))
        if len(selected) == config.MAX_FINGER_COUNT:
            break
    return tuple((x + peak_x, y + int(round(peak_y))) for peak_x, peak_y in sorted(selected))


def _estimate_thumb_tip(
    contour: np.ndarray,
    bounding_box: tuple[int, int, int, int],
    centroid_x: float,
    centroid_y: float,
    existing_tips: tuple[Point, ...],
) -> Point | None:
    """Find a one-sided lateral protrusion in the palm band as a thumb tip."""
    x, y, width, height = bounding_box
    points = contour.reshape(-1, 2)
    band_top = y + int(height * config.THUMB_PROFILE_TOP_RATIO)
    band_bottom = min(
        y + int(height * config.THUMB_PROFILE_BOTTOM_RATIO),
        int(centroid_y + height * config.THUMB_MAX_CENTROID_BELOW_RATIO),
    )
    band_points = points[(points[:, 1] >= band_top) & (points[:, 1] <= band_bottom)]
    if len(band_points) == 0:
        return None

    left_tip = band_points[int(np.argmin(band_points[:, 0]))]
    right_tip = band_points[int(np.argmax(band_points[:, 0]))]
    left_extent = centroid_x - float(left_tip[0])
    right_extent = float(right_tip[0]) - centroid_x
    minimum_extent = width * config.THUMB_MIN_SIDE_EXTENT_RATIO
    minimum_imbalance = width * config.THUMB_MIN_SIDE_IMBALANCE_RATIO

    candidate: np.ndarray | None = None
    if left_extent >= minimum_extent and left_extent - right_extent >= minimum_imbalance:
        candidate = left_tip
    elif right_extent >= minimum_extent and right_extent - left_extent >= minimum_imbalance:
        candidate = right_tip
    if candidate is None:
        return None
    if centroid_y - float(candidate[1]) < height * config.THUMB_MIN_ABOVE_CENTROID_RATIO:
        return None

    thumb_point = int(candidate[0]), int(candidate[1])
    if any(
        abs(thumb_point[0] - tip[0]) < config.FINGERTIP_MIN_SEPARATION_PIXELS
        for tip in existing_tips
    ):
        return None
    return thumb_point


def detect_hand(mask: np.ndarray) -> HandDetection | None:
    """Find the largest usable contour and describe its hull and valleys."""
    solid_mask = fill_mask_holes(mask)
    contours, _ = cv2.findContours(
        solid_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return None
    maximum_area = mask.size * config.MAX_CONTOUR_MASK_AREA_RATIO
    valid_contours = [
        candidate
        for candidate in contours
        if config.MIN_CONTOUR_AREA <= cv2.contourArea(candidate) <= maximum_area
    ]
    if not valid_contours:
        return None
    raw_contour = max(valid_contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(raw_contour, True)
    epsilon = max(
        config.CONTOUR_APPROXIMATION_MIN_PIXELS,
        perimeter * config.CONTOUR_APPROXIMATION_RATIO,
    )
    contour = cv2.approxPolyDP(raw_contour, epsilon, True)
    if len(contour) < 3:
        contour = raw_contour
    contour_area = float(cv2.contourArea(contour))

    hull_indices = cv2.convexHull(contour, returnPoints=False)
    if hull_indices is None or len(hull_indices) < 3:
        return None
    hull = cv2.convexHull(contour, returnPoints=True)
    if hull is None or len(hull) < 3:
        return None
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 0.0:
        return None

    defect_geometries: list[DefectGeometry] = []
    defect_contour = contour
    try:
        defects = cv2.convexityDefects(contour, hull_indices)
    except cv2.error:
        defect_contour = raw_contour
        raw_hull_indices = cv2.convexHull(raw_contour, returnPoints=False)
        try:
            defects = cv2.convexityDefects(raw_contour, raw_hull_indices)
        except cv2.error:
            defects = None
    if defects is not None:
        for row in defects.reshape(-1, 4):
            start_index, end_index, far_index, depth_fixed = (int(value) for value in row)
            defect_geometries.append(
                DefectGeometry(
                    _point(defect_contour[start_index]),
                    _point(defect_contour[end_index]),
                    _point(defect_contour[far_index]),
                    depth_fixed / 256.0,
                )
            )

    x, y, width, height = cv2.boundingRect(contour)
    moments = cv2.moments(contour)
    centroid_x = (
        moments["m10"] / moments["m00"]
        if moments["m00"] != 0.0
        else x + width / 2.0
    )
    centroid_y = (
        moments["m01"] / moments["m00"]
        if moments["m00"] != 0.0
        else y + height / 2.0
    )
    topmost_y = min(int(point[0][1]) for point in contour)
    bounding_box = (x, y, width, height)
    solidity = contour_area / hull_area
    if 1.0 - solidity >= config.FINGERTIP_MIN_CONTOUR_CONCAVITY:
        tips = _estimate_tips(solid_mask, raw_contour, bounding_box)
    else:
        tips = ()
    if 0 < len(tips) < config.MAX_FINGER_COUNT:
        thumb_tip = _estimate_thumb_tip(contour, bounding_box, centroid_x, centroid_y, tips)
        if thumb_tip is not None:
            tips = tuple(sorted((*tips, thumb_tip)))
    return HandDetection(
        contour=contour,
        hull=hull,
        defects=tuple(defect_geometries),
        tip_points=tips,
        contour_area=contour_area,
        hull_area=hull_area,
        bounding_box=bounding_box,
        centroid_x=centroid_x,
        topmost_y=topmost_y,
        centroid_y=centroid_y,
    )