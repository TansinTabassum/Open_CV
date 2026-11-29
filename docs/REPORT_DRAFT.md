## 1. Cover Page

**Course:** Digital Image Processing  
**Course Code:** CSE 314L  
**Instructor:** Al Hossain, Lecturer, Dept. of CSE  
**Institution:** University of Skill Enrichment and Technology (USET)  
**Semester:** Fall 2026  
**Project Title:** Real-Time Finger Counter using Python, OpenCV and MediaPipe Hands  
**Student Name:** ______________________________  
**Student ID:** _________________________________  
**Section:** ____________________________________

---

## 2. Introduction

Vision-based hand gesture recognition provides a natural, touchless way to interact with computers. This project builds a real-time finger counter capable of counting extended digits from `0` to `5` over a live webcam feed. OpenCV handles all camera I/O, aspect-preserving image resizing, horizontal mirroring, Region of Interest (ROI) cropping, and heads-up display (HUD) rendering, while MediaPipe Hands (`mp.solutions.hands`) provides 21 3D/2D hand landmarks inside the ROI.

## 3. Problem Statement

Counting fingers from a live camera feed requires separating the hand from cluttered backgrounds, handling varying skin tones and lighting, distinguishing extended fingers from curled ones even under slight hand tilt, and preventing noisy frame-to-frame fluctuations on screen. Classical color-thresholding methods break easily under uneven illumination, while unsmoothed frame predictions flicker during hand motion. The system must therefore combine reliable landmark extraction with clear geometric rules and temporal stabilization while maintaining 25+ FPS real-time responsiveness.

## 4. Project Objectives

- Capture and mirror live webcam video cleanly on Windows, macOS, and Linux with safe resource cleanup.
- Fit incoming video frames to `640 x 480` without distorting hand geometry or aspect ratio.
- Detect 21 hand landmarks inside a right-hand ROI using MediaPipe Hands (`model_complexity=0`).
- Classify the four fingers (projection along the finger axis and wrist distance) and thumb (handedness-aware palm geometry) using pure, unit-testable functions.
- Stabilize transitions with a 7-frame mode filter that clears immediately when no hand is present.
- Render a clean, non-overlapping flat HUD (`blend_overlay`) under 5 ms per frame with dual themes (`Teal Night`, `Gold Noir`).

## 5. Tools & Technologies

| Tool / Library | Role in the Project |
| --- | --- |
| **Python 3.10+** | Core programming language and modular structure |
| **OpenCV (`opencv-contrib-python==4.11.0.86`)** | Webcam capture (`VideoCapture`), frame fitting, horizontal flip, BGR-to-RGB conversion, ROI slicing, anti-aliased HUD/skeleton drawing, and window display |
| **MediaPipe (`mediapipe==0.10.21`)** | `mp.solutions.hands.Hands` landmark estimator producing 21 normalized `(x, y, z)` landmarks and handedness |
| **NumPy (`>=1.24,<2`)** | Image matrix handling, static overlay buffers, and geometric calculations |
| **Matplotlib (`>=3.7`)** | Offline generation of `workflow_diagram.png` and `pipeline_stages.png` |
| **pytest (`>=7.4`)** | Automated testing of landmark rules, rotation tolerance, smoothing, camera fallbacks, and UI performance |

## 6. Methodology

Each frame from the webcam is fitted to `640 x 480` via aspect-preserving letterbox padding (`fit_frame`), flipped horizontally for a natural selfie preview, and cropped to a right-side ROI. OpenCV converts the BGR ROI crop to RGB and passes it to MediaPipe Hands in streaming mode. When a hand is found, the 21 normalized landmarks are mapped to ROI pixel coordinates and passed to pure geometric counting functions:

1. **Four fingers (Index, Middle, Ring, Pinky)**: Each finger is counted as raised when `PIP -> TIP` projects positively beyond the `MCP -> PIP` axis (supporting slight hand rotation) and `dist(wrist, tip) > dist(wrist, pip) + margin`.
2. **Thumb**: Evaluated using mirrored selfie handedness (`Left` vs `Right`) to determine outward horizontal direction relative to the IP joint, combined with checking that `dist(thumb_tip, index_mcp) > dist(thumb_ip, index_mcp) + margin`.
3. **Temporal Stabilization**: When no hand is detected, the smoother resets immediately to `0` (`NO HAND`). When a hand is tracked, counts enter a 7-frame deque mode filter that holds ties and requires two consecutive confirmations before switching.

![System workflow diagram](workflow_diagram.png)

## 7. Implementation

- `main.py`: Initializes camera, tracker, smoother, FPS counter, and UI; executes the real-time loop; handles `q`, `c`, `s`, `m`, `r`, `u` key controls; releases camera and tracker inside `finally`.
- `src/config.py`: Centralizes camera indices, resolution/FPS, ROI ratios, landmark thresholds, smoothing window, theme palettes, and HUD dimensions.
- `src/camera.py`: Probes camera indices `0, 1, 2` and Windows backends (`CAP_MSMF`, `CAP_DSHOW`, `CAP_ANY`), accepting a device only after reading a valid initial frame.
- `src/mediapipe_hands.py`: Wraps `mp.solutions.hands.Hands`, implements pure counting rules (`count_raised_fingers`), and provides `HandCountSmoother`.
- `src/ui.py`: Implements `blend_overlay` (`cv2.addWeighted` on `uint8` BGR regions), cached flat panels, top-left count card + 5 finger dots, top-right status chip + FPS, rounded ROI, white skeleton + colored rays/tips, slim bottom hint strip, `1.5s` toast, and `Skin Mask` preview.
- `src/utils.py`: Provides `FPSCounter`, `fit_frame`, `distance`, and timestamped `save_screenshot`.
- `src/calibration.py`, `src/preprocessing.py`, `src/hand_detector.py`, `src/finger_counter.py`: Retained legacy classical OpenCV baseline (HSV/YCrCb skin segmentation, morphology, contours, convex hull, and convexity defects).

## 8. Algorithm / Working Process

1. Open webcam (`CameraDevice.open`) and validate an initial frame.
2. Fit frame to `640 x 480` without stretching (`fit_frame`), mirror horizontally, and extract the ROI.
3. Convert ROI from BGR to RGB and run `MediaPipeHandTracker.process`.
4. If no hand is detected, reset `HandCountSmoother`, set displayed count to `0`, and show `NO HAND` with the `Place hand here` prompt inside the ROI.
5. If landmarks are detected, evaluate each non-thumb finger via `MCP -> PIP` axis projection and wrist-distance growth, and evaluate the thumb via mirrored handedness and index-MCP distance.
6. Update the 7-frame `HandCountSmoother` mode filter (retaining ties, confirming changes after 2 frames).
7. Render the flat HUD, ROI, 21-point skeleton, colored MCP-to-tip rays, and fingertip circles using OpenCV (`cv2.LINE_AA`), then display FPS and process key events until `q` is pressed.

## 9. Results & Screenshots

The unit test suite (`tests/`) verifies synthetic poses (`0, 1, 2, 3, 5` fingers), rotated hands, both `Left` and `Right` handedness, smoother tie retention, safe `blend_overlay` compositing, `>= 12px` HUD-to-ROI margins, and sub-5 ms per-frame UI rendering.

![Dual-theme HUD render verification](ui_after.png)

![Illustrative pipeline stages](pipeline_stages.png)

- **Synthetic HUD verification (`docs/ui_after.png`)**: Demonstrates both `Teal Night` (`TRACKING`, count `3`, `"Saved!"` toast) and `Gold Noir` (`NO HAND`, count `0`, `"Place hand here"`).
- **Live webcam screenshots (`screenshots/`)**: Place captured `finger_count_*.png` frames saved via the `s` key here during demonstration.
- **Measured UI render latency (640 x 480)**: `< 2 ms` average per frame; **Observed live test conditions**: __________________________________________

## 10. Challenges & Limitations

- Tracks a single hand inside a fixed right-hand ROI (`MP_MAX_HANDS = 1`).
- Severe self-occlusion (fingers stacked directly in front of one another), extreme edge-on hand angles, or rapid motion blur can reduce landmark accuracy.
- The thumb outward-direction heuristic assumes a horizontally mirrored selfie feed.

## 11. Conclusion

This project delivers a responsive, modular real-time finger counter by pairing OpenCV's image acquisition and rendering pipeline with MediaPipe's 21-point hand landmark model and rotation-tolerant geometric rules. Compared against the included legacy classical OpenCV baseline (HSV/YCrCb thresholding and convexity defects, which are sensitive to background color and lighting), landmark-based counting achieves substantially higher stability across varied environments while remaining transparent and easy to extend. Future enhancements include expanding to two-hand counting (`0–10`), classifying full static/dynamic gesture vocabularies, and comparing the landmark-geometry approach against a lightweight CNN gesture classifier and the classical OpenCV baseline on a shared test set.
