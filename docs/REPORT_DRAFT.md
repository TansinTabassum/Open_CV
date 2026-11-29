## 1. Cover Page

**Course:** Digital Image Processing  
**Course Code:** CSE 314L  
**Instructor:** Al Hossain, Lecturer, Dept. of CSE  
**Institution:** University of Skill Enrichment and Technology  
**Semester:** Fall 2026  
**Project Title:** Real-Time Finger Counter using Python and OpenCV  
**Student Name:** ______________________________  
**Student ID:** _________________________________  
**Section:** ____________________________________

---

## 2. Introduction

Hand gestures provide a simple way to communicate with a computer. This project detects one hand in a live webcam stream and counts extended fingers from MediaPipe's 21 hand landmarks. OpenCV captures and displays the video, while MediaPipe Hands supplies tracked wrist, joint, and fingertip coordinates.

## 3. Problem Statement

The system must identify one hand in real time, distinguish extended fingers from folded fingers, and produce a stable count from zero to five. Single-frame landmark estimates can fluctuate during movement, so the app combines joint geometry with a short rolling vote.

## 4. Project Objectives

- Capture and mirror live webcam frames at a practical resolution.
- Track the 21 hand landmarks inside a fixed ROI using MediaPipe Hands.
- Count the thumb and four fingers from joint extension and handedness-aware thumb geometry.
- Render the hand skeleton, straight fingertip rays, colored tips, ROI, and live count/FPS panel.
- Reduce short-term count flicker with a seven-frame mode smoother.
- Test landmark-count rules and smoothing independently from camera hardware.

## 5. Tools & Technologies

Python 3.10+, OpenCV contrib, MediaPipe 0.10.21, NumPy, Matplotlib, and pytest are used. OpenCV captures, resizes, mirrors, and displays frames. MediaPipe's `mp.solutions.hands.Hands` tracks the 21 landmarks. Matplotlib generates documentation figures only. Pytest checks landmark rules, smoothing, and rendering.

## 6. Methodology

Each camera frame is fitted to 640 x 480 without distorting its aspect ratio, mirrored, and cropped to a right-side ROI. The ROI is converted from BGR to RGB and passed to MediaPipe Hands in video mode. The returned 21 normalized landmarks are converted to ROI pixel coordinates. Index, middle, ring, and pinky extension is evaluated from fingertip versus PIP height and distance from the wrist. The thumb uses the handedness label and distance from the index MCP to distinguish an outward extended thumb from a folded thumb. The count is stabilized by the mode of the last seven frames, with two consecutive confirmations before changing the displayed value. OpenCV draws the white skeleton, straight colored fingertip rays, colored tip markers, ROI, and count/FPS panel.

![System workflow diagram](workflow_diagram.png)

## 7. Implementation

`main.py` owns webcam setup, the MediaPipe tracker, the frame loop, and `q/s/r` controls. `config.py` stores camera, ROI, landmark, smoothing, and color settings. `camera.py` tries platform camera backends and validates a first frame. `mediapipe_hands.py` wraps `mp.solutions.hands.Hands`, converts landmarks, counts raised digits, and smooths counts. `ui.py` draws the ROI, 21-point skeleton, colored straight finger rays, joint/tip markers, and count/FPS HUD. `utils.py` handles aspect-preserving frame fitting, FPS, and screenshots. Legacy classical-pipeline modules remain in `src/` but are not used by the current entrypoint. Unit tests cover 0–5 synthetic landmark poses and rendering.

## 8. Algorithm / Working Process

1. Open the webcam with a backend that successfully returns an initial frame.
2. Fit each frame to 640 x 480 without stretching, mirror it, and crop the configured ROI.
3. Convert the ROI to RGB and process it with `mp.solutions.hands.Hands` in streaming mode.
4. Convert normalized landmark coordinates to ROI pixels and retrieve the handedness classification.
5. For each non-thumb finger, count it as raised when its tip is above its PIP joint by a small margin and its wrist-to-tip distance exceeds the wrist-to-PIP distance.
6. Count the thumb when its tip moves outward from the IP joint in the handedness-appropriate direction and farther from the index MCP than the IP joint.
7. Draw all hand connections and joint dots. For each raised digit, draw a straight MCP/base-to-tip ray and a distinct colored fingertip marker.
8. Append the 0–5 count to a seven-frame deque. Display its mode, retaining the current count on ties and requiring two consecutive frames before changing it.
9. Display count, FPS, and key help. `s` saves the annotated image, `r` clears count history, and `q` exits and closes both camera and MediaPipe resources.

## 9. Results & Screenshots

The generated stage figure is a synthetic illustration of the landmark workflow, not evidence from a physical camera. Insert a real annotated application capture in `screenshots/` after running the project. Test fist, one through five fingers, and thumb extension under consistent lighting.

![Illustrative pipeline stages](pipeline_stages.png)

**Application screenshot:** `screenshots/` (add a captured `finger_count_*.png` image here).  
**Observed counts / test conditions:** __________________________________________

## 10. Challenges & Limitations

Landmark quality may fall under occlusion, fast motion, poor light, unusual hand orientation, or when fingers touch. The current interface tracks one hand inside a fixed ROI. MediaPipe handedness is interpreted for a mirrored selfie view. A future version could support both hands, gesture labels, or a more configurable smoothing/latency trade-off.

## 11. Conclusion

The project demonstrates a real-time hand landmark pipeline using MediaPipe Hands and OpenCV rendering. It provides an ROI, 21-point skeleton, fingertip rays and markers, stable counting, screenshot capture, and unit tests. Future work could add two-hand counting, gesture classification, and configurable tracking for rotated hands.