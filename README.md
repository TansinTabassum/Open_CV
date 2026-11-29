<div align="center">

# Real-Time Finger Counter

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-0097A7)](https://developers.google.com/mediapipe)
[![pytest](https://img.shields.io/badge/Tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-555555)](#installation)

Real-time single-hand finger counter (0–5) built with Python, OpenCV, and MediaPipe Hands (`mp.solutions.hands`) for **CSE 314L: Digital Image Processing**.

</div>

---

## Table of Contents

- [Overview](#overview)
- [Academic Context](#academic-context)
- [Features](#features)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Controls](#controls)
- [Tips for Best Results](#tips-for-best-results)
- [Testing](#testing)
- [Documentation and Figures](#documentation-and-figures)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Author](#author)

---

## Overview

This application opens a live webcam stream, tracks 21 hand landmarks inside a right-hand Region of Interest (ROI) using MediaPipe Hands, determines which digits are extended, stabilizes the count over time, and renders a clean, low-latency HUD with OpenCV.

| Gesture | Raised Digits | Displayed Count |
| --- | --- | --- |
| Closed fist | None | `0` |
| Index finger up | Index | `1` |
| Victory / peace sign | Index + Middle | `2` |
| Three-finger sign | Thumb + Index + Pinky | `3` |
| Open palm | Thumb + Index + Middle + Ring + Pinky | `5` |

---

## Academic Context

| Field | Details |
| --- | --- |
| **Course** | Digital Image Processing |
| **Course Code** | CSE 314L |
| **Instructor** | Al Hossain, Lecturer, Dept. of CSE |
| **Institution** | University of Skill Enrichment and Technology (USET) |
| **Semester** | Fall 2026 |

---

## Features

- **Real-time MediaPipe tracking**: Uses lightweight one-hand tracking (`model_complexity=0`) for 25+ FPS performance.
- **Rotation-tolerant finger logic**: Projects `PIP -> TIP` along each finger's `MCP -> PIP` axis and compares wrist-to-tip vs wrist-to-PIP distance, handling slight hand rotation reliably.
- **Handedness-aware thumb detection**: Accounts for horizontal selfie mirroring using MediaPipe handedness and index-MCP distance geometry.
- **Seven-frame temporal smoother**: Mode filter with tie retention and 2-frame confirmation; resets immediately to `0` (`NO HAND`) when no hand is detected.
- **Aspect-preserving video pipeline**: Mirrors frames horizontally and fits them into `640 x 480` via letterboxing (`fit_frame`) without geometric distortion.
- **Flat, fast HUD**: Compact `150 x 90` top-left count card, 5 finger indicator dots, top-right status chip (`TRACKING` / `NO HAND`) with FPS readout, rounded ROI guide, white skeleton with colored MCP-to-tip rays and fingertip circles, slim bottom key-hint bar, `1.5s` save toast, and switchable `Teal Night` / `Gold Noir` themes.
- **Legacy classical baseline**: Preserves HSV/YCrCb skin-masking, morphology, contour, convex hull, and convexity-defect modules (`calibration.py`, `preprocessing.py`, `hand_detector.py`, `finger_counter.py`) for comparison and viva reference.

---

## How It Works

```mermaid
flowchart LR
    A[Start] --> B[Open Webcam]
    B --> C[Capture & Fit 640x480 Frame]
    C --> D[Mirror & Crop ROI]
    D --> E[MediaPipe Hands 21 Landmarks]
    E --> F{Hand Detected?}
    F -- No --> G[Reset Smoother & Count = 0]
    F -- Yes --> H[Evaluate Finger & Thumb Geometry]
    H --> I[7-Frame Mode Filter]
    G --> J[Render HUD & Overlay]
    I --> J
    J --> K{Press q?}
    K -- No --> C
    K -- Yes --> L[Release Camera & Exit]
```

1. **Capture & Fit**: `CameraDevice` opens the first working camera and `fit_frame` scales the frame to `640 x 480` using black letterbox padding so hand aspect ratios stay true.
2. **Mirror & Crop**: The frame is horizontally flipped (`cv2.flip(..., 1)`) for natural selfie interaction, and the right-side ROI is sliced out.
3. **Landmark Inference**: The ROI is converted from BGR to RGB and passed to `mp.solutions.hands.Hands`.
4. **Pure Geometric Counting**:
   - **Index, Middle, Ring, Pinky**: Extended if the tip projects beyond the PIP joint along the `MCP -> PIP` direction and `dist(wrist, tip) > dist(wrist, pip) + margin`.
   - **Thumb**: Extended if the tip moves outward from the IP joint according to mirrored handedness and farther from the index MCP than the IP joint.
5. **Smoothing & State**: If no hand is found, the smoother clears immediately and displays `NO HAND` with count `0`. Otherwise, a 7-frame mode filter stabilizes transitions.
6. **Display**: `PremiumFingerCounterUI` renders the flat translucent HUD via safe `uint8` `cv2.addWeighted` blending (`blend_overlay`) and draws the skeleton, rays, and fingertip markers.

---

## Tech Stack

| Component | Purpose |
| --- | --- |
| **Python 3.10+** | Core runtime and type-annotated application logic |
| **OpenCV (`opencv-contrib-python==4.11.0.86`)** | Camera capture, resizing, mirroring, ROI cropping, shapes, text, and display |
| **MediaPipe (`mediapipe==0.10.21`)** | `mp.solutions.hands` 21-point hand landmark prediction |
| **NumPy (`>=1.24,<2`)** | Frame arrays, static overlay buffers, and geometry calculations |
| **Matplotlib (`>=3.7`)** | Offline generation of workflow and pipeline documentation figures only |
| **pytest (`>=7.4`)** | Camera-independent unit, gesture, smoothing, and rendering verification |

---

## Project Structure

```text
finger_counter/
├── main.py                              # Application entrypoint and live webcam loop
├── requirements.txt                     # Pinned dependencies
├── README.md                            # Project documentation
├── src/
│   ├── __init__.py
│   ├── config.py                        # Camera, ROI, landmark, smoothing, and UI constants
│   ├── camera.py                        # Multi-index / multi-backend webcam wrapper
│   ├── mediapipe_hands.py               # MediaPipe wrapper, pure counting rules, smoother
│   ├── ui.py                            # Flat HUD renderer, blend_overlay helper, themes
│   ├── utils.py                         # FPSCounter, fit_frame, distance, save_screenshot
│   ├── calibration.py                   # [Legacy] Classical HSV/YCrCb calibration helper
│   ├── preprocessing.py                 # [Legacy] Classical skin-masking & morphology
│   ├── hand_detector.py                 # [Legacy] Classical contour, hull, and defect extractor
│   └── finger_counter.py                # [Legacy] Cosine-rule defect counter & smoother
├── tests/
│   ├── test_finger_counter.py           # Legacy classical finger-counter tests
│   ├── test_cv_pipeline.py              # Camera, mask, calibration, and fit_frame tests
│   ├── test_gesture_shapes.py           # Legacy contour/defect and draw_frame tests
│   ├── test_main.py                     # Startup and camera-cleanup failure test
│   ├── test_mediapipe_hand_counter.py   # 0/1/2/3/5, rotation, handedness, and smoother tests
│   └── test_mediapipe_render.py         # HUD margins, blend_overlay, theme, and <5 ms tests
├── docs/
│   ├── generate_diagrams.py             # Matplotlib generator for report figures
│   ├── workflow_diagram.png             # System workflow flowchart
│   ├── pipeline_stages.png              # Synthetic pipeline stages illustration
│   ├── ui_after.png                     # Sample 640x480 HUD render in both themes
│   ├── REPORT_DRAFT.md                  # Academic project report draft
│   └── VIVA_NOTES.md                    # Module guide and 25+ viva Q&A
└── screenshots/                         # Timestamped PNG captures saved via 's'
```

---

## Installation

Use Python 3.10 or newer. From inside `finger_counter/`:

```powershell
python -m venv .venv
```

Activate the virtual environment and install dependencies:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

---

## Usage

Run the application from `finger_counter/` with a webcam connected:

```powershell
python main.py
```

### Camera Index & Backend Behavior

- `CameraDevice.open()` iterates over `CAMERA_INDEXES = (0, 1, 2)` and requests `640 x 480` at `30` FPS.
- On **Windows**, it probes backends in order: `cv2.CAP_MSMF` (Media Foundation) -> `cv2.CAP_DSHOW` (DirectShow) -> `cv2.CAP_ANY`. On macOS/Linux, it uses `cv2.CAP_ANY`.
- A backend is accepted **only after** `capture.read()` returns a valid non-empty initial frame.
- If no camera succeeds, the app prints a clear error message and exits with status `1` while ensuring `release()` and `cv2.destroyAllWindows()` run in `finally`.

---

## Controls

| Key | Action |
| --- | --- |
| `q` | Quit cleanly and release webcam and OpenCV windows |
| `c` | Reinitialize the MediaPipe hand tracker and reset count history |
| `s` | Save annotated frame to `screenshots/` (and clean copy if `SAVE_CLEAN_SCREENSHOT = True`) |
| `m` | Toggle the plain `Skin Mask` ROI preview window |
| `r` | Reset the 7-frame smoothing history |
| `u` | Switch theme between `Teal Night` (`#00E5C3`) and `Gold Noir` (`#FFC857`) |

---

## Tips for Best Results

- Place one hand inside the rounded ROI on the right side of the frame with the palm facing the camera.
- Keep fingers separated and avoid overlapping fingers behind one another.
- Use even lighting to minimize motion blur and improve landmark stability.
- Slight hand tilt is supported; keep the thumb clearly separated from the palm for accurate `0` vs `1` or `5` detection.

---

## Testing

Run the complete test suite (including synthetic 0/1/2/3/5 poses, rotated poses, left/right handedness, smoother ties, `blend_overlay`, HUD margins, and `< 5 ms` render timing):

```powershell
python -m pytest -q -s
```

---

## Documentation and Figures

Regenerate both Matplotlib figures (`workflow_diagram.png` and `pipeline_stages.png`):

```powershell
python docs/generate_diagrams.py
```

> **Note**: `docs/pipeline_stages.png` is a synthetic illustration of the landmark overlay stages, and `docs/ui_after.png` is a synthetic HUD render across both themes. Capture real webcam screenshots into `screenshots/` using the `s` key.

---

## Configuration

All tunable parameters live in [src/config.py](file:///c:/Users/yashp/Desktop/Open_CV/finger_counter/src/config.py):

- **Camera & Frame**: `FRAME_WIDTH`, `FRAME_HEIGHT`, `CAMERA_INDEXES`, `CAMERA_REQUESTED_FPS`
- **ROI Placement**: `ROI_LEFT_RATIO`, `ROI_RIGHT_RATIO`, `ROI_TOP_RATIO`, `ROI_BOTTOM_RATIO`
- **MediaPipe & Counting**: `MP_MAX_HANDS`, `MP_MODEL_COMPLEXITY`, `MP_MIN_DETECTION_CONFIDENCE`, `MP_MIN_TRACKING_CONFIDENCE`, `MP_FINGER_VERTICAL_MARGIN`, `MP_FINGER_EXTENSION_MARGIN`, `MP_THUMB_X_MARGIN`, `MP_THUMB_EXTENSION_MARGIN`
- **Smoothing**: `MP_SMOOTHING_WINDOW`, `MP_COUNT_MODE_MIN_RATIO`, `MP_COUNT_CHANGE_CONFIRMATIONS`
- **HUD & Themes**: `THEME`, `DEFAULT_THEME`, `UI_LAYOUT`, `SAVE_CLEAN_SCREENSHOT`

---

## Troubleshooting

| Symptom | What to Check |
| --- | --- |
| `Camera error: No webcam could be opened` | Close other apps using the webcam, verify OS camera permissions, reconnect the camera, or edit `CAMERA_INDEXES` in `src/config.py`. |
| `NO HAND` stays displayed | Keep the entire hand inside the right-side ROI, improve lighting, and reduce fast hand motion. |
| Thumb is miscounted | Face the palm toward the camera and extend the thumb clearly outward from the index knuckle. |
| Count lags slightly when changing poses | `MP_SMOOTHING_WINDOW` (`7`) and `MP_COUNT_CHANGE_CONFIRMATIONS` (`2`) filter flicker; lower them in `src/config.py` for faster response. |
| Low FPS on older CPUs | Ensure `MP_MODEL_COMPLEXITY = 0` and keep background applications closed. |

---

## Limitations

- Tracks **one hand** at a time inside the designated ROI (`MP_MAX_HANDS = 1`).
- Severe occlusion, extreme out-of-plane rotation (side-on edge of hand), or fingers pressed tightly together can degrade MediaPipe landmark accuracy.
- Mirrored selfie handedness assumes the webcam feed is mirrored horizontally (enabled by default).

---

## Future Work

- **Two-hand counting (0–10)**: Set `MP_MAX_HANDS = 2` and aggregate per-hand counts.
- **Named gesture recognition**: Classify static gestures (thumbs up, fist, victory, OK, rock) and dynamic swipes.
- **Model comparison**: Benchmark MediaPipe landmarks against a lightweight CNN classifier and the legacy HSV/YCrCb OpenCV contour baseline.

---

## Author

- **Name**: ______________________________
- **Student ID**: ________________________
- **Section**: ___________________________
- **Course**: CSE 314L — Digital Image Processing, USET (Fall 2026)
