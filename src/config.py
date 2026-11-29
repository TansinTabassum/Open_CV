"""Central defaults for the camera, image-processing pipeline, and display."""

from __future__ import annotations

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_INDEXES = (0, 1, 2)
CAMERA_REQUESTED_FPS = 30
MP_MAX_HANDS = 1
MP_MODEL_COMPLEXITY = 0
MP_MIN_DETECTION_CONFIDENCE = 0.62
MP_MIN_TRACKING_CONFIDENCE = 0.62
MP_SMOOTHING_WINDOW = 7
MP_COUNT_CHANGE_CONFIRMATIONS = 2
MP_COUNT_MODE_MIN_RATIO = 0.60
MP_FINGER_VERTICAL_MARGIN = 0.008
MP_FINGER_EXTENSION_MARGIN = 0.018
MP_THUMB_X_MARGIN = 0.018
MP_THUMB_EXTENSION_MARGIN = 0.025

ROI_LEFT_RATIO = 0.52
ROI_RIGHT_RATIO = 0.97
ROI_TOP_RATIO = 0.14
ROI_BOTTOM_RATIO = 0.88

HSV_LOWER_DEFAULT = (0, 20, 70)
HSV_UPPER_DEFAULT = (25, 255, 255)
HSV_HUE_MAX = 179
YCRCB_LOWER = (0, 133, 77)
YCRCB_UPPER = (255, 173, 127)
CALIBRATION_TOLERANCE = (10, 55, 55)
YCRCB_CALIBRATION_TOLERANCE = (55, 22, 22)
CALIBRATION_SAMPLE_SIZE = 24

GAUSSIAN_KERNEL_SIZE = 7
MORPH_KERNEL_SIZE = 3
MORPH_OPEN_ITERATIONS = 1
MORPH_CLOSE_ITERATIONS = 1
MORPH_DILATE_ITERATIONS = 0
MASK_SMOOTHING_KERNEL_SIZE = 3
MIN_CONTOUR_AREA = 2500.0
MAX_CONTOUR_MASK_AREA_RATIO = 0.82
CONTOUR_APPROXIMATION_RATIO = 0.002
CONTOUR_APPROXIMATION_MIN_PIXELS = 1.5
MIN_DEFECT_DEPTH_RATIO = 0.045
MAX_FINGER_GAP_ANGLE_DEGREES = 85.0
MIN_DEFECT_ENDPOINT_SPAN_RATIO = 0.08
MAX_DEFECT_FAR_BELOW_CENTROID_RATIO = 0.08
MAX_DEFECT_FAR_Y_RATIO = 0.74
MAX_DEFECT_CENTROID_DISTANCE_RATIO = 0.60
SINGLE_FINGER_MIN_ASPECT_RATIO = 1.25
SINGLE_FINGER_TOP_OFFSET_RATIO = 0.18
SINGLE_FINGER_MAX_SOLIDITY = 0.96
MAX_FINGER_COUNT = 5
DEFECT_COUNT_CORROBORATION_MARGIN = 2
FINGERTIP_PROFILE_SMOOTHING = 7
FINGERTIP_PLATEAU_TOLERANCE = 0.5
FINGERTIP_MIN_PROMINENCE_RATIO = 0.015
FINGERTIP_MAX_Y_RATIO = 0.28
FINGERTIP_MAX_CAP_WIDTH_RATIO = 0.40
FINGERTIP_MIN_CONTOUR_CONCAVITY = 0.005
FINGERTIP_SEARCH_RADIUS_RATIO = 0.20
FINGERTIP_MIN_SEPARATION_RATIO = 0.045
FINGERTIP_MIN_SEPARATION_PIXELS = 5
THUMB_PROFILE_TOP_RATIO = 0.22
THUMB_PROFILE_BOTTOM_RATIO = 0.80
THUMB_MAX_CENTROID_BELOW_RATIO = 0.0
THUMB_MIN_ABOVE_CENTROID_RATIO = 0.15
THUMB_MIN_SIDE_IMBALANCE_RATIO = 0.05
THUMB_MIN_SIDE_EXTENT_RATIO = 0.32

SMOOTHING_WINDOW = 9
COUNT_CHANGE_CONFIRMATIONS = 3
COUNT_MODE_MIN_RATIO = 0.60
MAX_MISSED_HAND_FRAMES = 3
FPS_SMOOTHING_WINDOW = 15
TRACKBAR_MAX_VALUE = 255
SCREENSHOT_DIRECTORY = "screenshots"

WINDOW_MAIN = "Real-Time Finger Counter"
WINDOW_MASK = "Skin Mask"
WINDOW_TRACKBARS = "Skin Thresholds"
COLOR_ROI = (40, 220, 255)
COLOR_CONTOUR = (40, 210, 80)
COLOR_HULL = (255, 190, 30)
COLOR_DEFECT = (40, 40, 255)
COLOR_TEXT = (255, 255, 255)
COLOR_TEXT_SHADOW = (20, 20, 20)
COLOR_STATUS = (30, 230, 230)
DEFECT_MARKER_RADIUS = 5
TIP_MARKER_RADIUS = 7
HUD_MARGIN = 16
HUD_WIDTH = 210
HUD_HEIGHT = 106
HUD_BACKGROUND = (25, 34, 41)
HUD_LABEL_COLOR = (190, 210, 218)
MP_WHITE = (245, 248, 250)
MP_JOINT_COLOR = (245, 210, 150)
MP_PANEL_WIDTH = 260
MP_PANEL_HEIGHT = 112
MP_TIP_RADIUS_COMPAT = 9

THEME = {
    "Teal Night": {
        "panel": (22, 20, 18),
        "border": (220, 225, 230),
        "primary": (248, 248, 248),
        "secondary": (185, 190, 195),
        "accent": (195, 229, 0),
        "warning": (105, 105, 235),
        "dim": (85, 88, 92),
        "roi_border": (195, 200, 205),
        "joint": (150, 154, 160),
        "hull": (215, 220, 225),
        "skeleton": (195, 229, 0),
    },
    "Gold Noir": {
        "panel": (18, 18, 22),
        "border": (220, 225, 230),
        "primary": (248, 248, 248),
        "secondary": (185, 190, 195),
        "accent": (87, 200, 255),
        "warning": (105, 105, 235),
        "dim": (85, 88, 92),
        "roi_border": (195, 200, 205),
        "joint": (150, 154, 160),
        "hull": (215, 220, 225),
        "skeleton": (87, 200, 255),
    },
}
DEFAULT_THEME = "Teal Night"
SAVE_CLEAN_SCREENSHOT = False

UI_LAYOUT = {
    "reference_width": 640,
    "reference_height": 480,
    "min_scale": 0.65,
    "margin": 16,
    "max_count": 5,
    "card_width": 150,
    "card_height": 90,
    "card_radius": 10,
    "panel_opacity": 0.72,
    "panel_border_opacity": 0.25,
    "card_pad_x": 14,
    "card_label_y": 24,
    "card_count_y": 74,
    "label_font_scale": 0.45,
    "label_font_thickness": 1,
    "count_font_scale": 1.55,
    "count_font_thickness": 3,
    "dot_row_offset_y": 14,
    "dot_radius": 5,
    "dot_spacing": 24,
    "status_chip_width": 110,
    "status_chip_height": 28,
    "status_chip_radius": 10,
    "status_panel_opacity": 0.72,
    "status_dot_offset_x": 14,
    "status_dot_radius": 4,
    "status_text_offset_x": 26,
    "status_text_offset_y": 19,
    "status_font_scale": 0.43,
    "status_font_thickness": 1,
    "fps_gap": 10,
    "fps_font_scale": 0.43,
    "fps_font_thickness": 1,
    "roi_radius": 10,
    "roi_border_thickness": 1,
    "roi_corner_length": 14,
    "roi_corner_thickness": 2,
    "roi_caption_offset_y": 22,
    "roi_caption_font_scale": 0.44,
    "roi_caption_thickness": 1,
    "hull_thickness": 1,
    "skeleton_thickness": 1,
    "tip_radius": 4,
    "joint_radius": 2,
    "bottom_bar_height": 28,
    "bottom_bar_opacity": 0.72,
    "bottom_hint_text": "Q Quit | C Calibrate | S Save | M Mask | R Reset | U Theme",
    "hint_font_scale": 0.40,
    "hint_font_thickness": 1,
    "toast_text": "Saved!",
    "toast_duration_seconds": 1.5,
    "toast_bottom_gap": 10,
    "toast_font_scale": 0.48,
    "toast_font_thickness": 1,
    "mask_window_width": 320,
    "mask_window_height": 240,
    "mask_title_text": "Skin Mask",
    "mask_title_x": 12,
    "mask_title_y": 24,
    "mask_title_font_scale": 0.55,
    "mask_title_thickness": 1,
    "shadow_offset": 1,
    "cv_font_reference_size": 24,
    "compat_header_offset": 24,
    "compat_count_offset": 68,
    "compat_fps_x": 90,
    "compat_footer_offset": 18,
}