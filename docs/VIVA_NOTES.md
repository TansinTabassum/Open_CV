# Viva Notes — CSE 314L: Real-Time Finger Counter

## 1. Modules and Full Pipeline

- `main.py`: Opens a validated camera, fits and mirrors frames, crops the ROI, calls `MediaPipeHandTracker`, resets smoothing on no-hand or updates the 7-frame mode filter, renders the HUD, and handles `q`, `c`, `s`, `m`, `r`, and `u`. A `finally` block guarantees camera, tracker, and OpenCV windows close cleanly even on errors.
- `src/config.py`: Centralizes camera resolution/FPS, ROI ratios, MediaPipe confidence thresholds, geometric margins, smoother parameters, theme palettes (`Teal Night` and `Gold Noir`), and all HUD dimensions/opacities.
- `src/camera.py`: Probes camera indices `(0, 1, 2)` and Windows backends (`CAP_MSMF`, `CAP_DSHOW`, `CAP_ANY`), requesting 30 FPS and accepting a backend only after it reads a valid first frame.
- `src/mediapipe_hands.py`: Wraps `mp.solutions.hands.Hands`, maps the 21 normalized landmarks to ROI pixels, evaluates rotation-tolerant finger extension and mirrored-selfie thumb rules (`count_raised_fingers`), and stabilizes counts with `HandCountSmoother`.
- `src/ui.py`: Draws the clean flat HUD, ROI, white hand skeleton, colored MCP-to-tip rays, joint dots, and colored fingertip circles using safe `uint8` `cv2.addWeighted` blending (`blend_overlay`). **Note: The UI is strictly a presentation layer and does not affect the DIP/landmark detection pipeline.**
- `src/utils.py`: Fits frames without aspect-ratio distortion (`fit_frame`), estimates rolling FPS (`FPSCounter`), computes Euclidean distance, and writes timestamped PNG screenshots (`save_screenshot`).
- **Legacy classical DIP modules (retained as reference baseline, not run in `main.py`)**:
  - `src/calibration.py`: Median HSV/YCrCb skin calibration and optional trackbars.
  - `src/preprocessing.py`: Dual-space (`HSV` + `YCrCb`) skin masking, Gaussian blur, and morphological cleaning.
  - `src/hand_detector.py`: Hole filling, largest contour extraction, convex hull, and convexity defects.
  - `src/finger_counter.py`: Cosine-rule defect filtering (`angle < 90°`) and smoothing.

**Full live pipeline**:  
`Webcam Frame` -> `Aspect-Preserving Fit (640x480)` -> `Horizontal Mirror` -> `ROI Crop` -> `BGR -> RGB` -> `MediaPipe Hands (21 Landmarks)` -> `Geometric Finger & Thumb Rules` -> `Reset (if no hand) or 7-Frame Mode Filter` -> `OpenCV HUD & Hand Overlay` -> `Display`

---

## 2. Why MediaPipe vs OpenCV, and How the Legacy Classical Pipeline Works

- **What OpenCV does**: Captures webcam video, fits frames without distortion (`fit_frame`), mirrors horizontally, crops the ROI, converts color spaces (`BGR` to `RGB`), computes convex hulls, renders all HUD panels (`cv2.addWeighted`), draws anti-aliased shapes/text (`cv2.LINE_AA`), saves screenshots, and manages display windows.
- **Why MediaPipe was used**: Classical skin-color segmentation fails when skin-colored walls, wood, or changing lighting enter the ROI. MediaPipe Hands (`mp.solutions.hands`) robustly predicts 21 3D/2D hand landmarks regardless of background clutter or skin tone, while keeping inference lightweight (`model_complexity=0`) without training a custom deep learning model.
- **How the legacy classical pipeline works**:
  1. **HSV vs YCrCb skin mask (`preprocessing.py`)**: Converts BGR to both HSV (separates Hue/color from Value/brightness) and YCrCb (separates luminance `Y` from red/blue chrominance `Cr, Cb`), combining masks via bitwise OR to tolerate lighting shifts.
  2. **Gaussian blur & morphology (`preprocessing.py`)**: `GaussianBlur` reduces high-frequency sensor noise; `MORPH_OPEN` (erosion then dilation) removes tiny false white specks; `MORPH_CLOSE` (dilation then erosion) fills small dark gaps inside the hand.
  3. **Contours & convex hull (`hand_detector.py`)**: `findContours` selects the largest connected skin blob (assumed to be the hand); `convexHull` wraps the outer boundary like a rubber band stretched around the fingertips.
  4. **Convexity defects & why angle < 90° works (`finger_counter.py`)**: `convexityDefects` finds deep inward valleys between consecutive hull points (finger gaps). Using the **Law of Cosines** on triangle `(start_tip, valley_far, end_tip)`, an actual gap between two adjacent raised fingers forms an acute angle (`< 90°`), whereas wide palm curves or wrist transitions have obtuse angles (`> 90°`) and are rejected.

---

## 3. Likely Viva Questions (28 Q&A)

1. **What does the application do?** It tracks one hand inside a live webcam ROI and counts extended fingers from `0` to `5` in real time.
2. **What are the two main libraries used and their roles?** OpenCV handles camera capture, image preprocessing/resizing, ROI cropping, and HUD rendering; MediaPipe Hands (`mp.solutions.hands`) predicts the 21 hand landmarks.
3. **Why did you fit frames to `640 x 480` with letterboxing (`fit_frame`)?** Stretching a widescreen camera feed into `640 x 480` distorts landmark distances and angles; padding preserves the true aspect ratio.
4. **Why mirror the frame horizontally?** It creates a natural selfie-style view where moving your hand left moves the on-screen hand left.
5. **Why crop an ROI instead of running on the full frame?** It focuses tracking on the intended hand area, avoids background face/hand distractions, and reduces work per frame.
6. **What are the 21 MediaPipe landmarks?** Landmark `0` is the wrist, and each of the 5 digits has 4 landmarks (CMC/MCP base joints up to the fingertip: thumb tip `4`, index `8`, middle `12`, ring `16`, pinky `20`).
7. **How are index, middle, ring, and pinky classified as raised?** The vector `PIP -> TIP` must project positively past `PIP` along the `MCP -> PIP` finger axis, and `dist(wrist, tip)` must exceed `dist(wrist, pip)` by a margin.
8. **Why project along `MCP -> PIP` instead of just checking `tip.y < pip.y`?** Checking only `tip.y < pip.y` fails when the user tilts their hand; vector projection measures extension along the actual finger orientation.
9. **Why multiply x-differences by `aspect_ratio` in distance calculations?** Normalized `(x, y)` coordinates span `[0, 1]` across different pixel widths and heights; multiplying `dx` by `width / height` restores isotropic Euclidean geometry.
10. **How is the thumb counted?** It checks whether the thumb tip is outward from the IP joint along the direction expected for the predicted handedness (`Left` vs `Right` in mirrored view) and farther from the index MCP than the IP joint.
11. **Why does thumb detection need handedness?** In a mirrored view, a right hand's thumb extends to the left (`x` decreases) while a left hand's thumb extends to the right (`x` increases).
12. **What happens when no hand is detected?** The smoother resets immediately (`smoother.reset()`), displayed count becomes `0`, the status chip switches to `NO HAND`, and `Place hand here` appears in the ROI.
13. **Why use a 7-frame mode smoother?** Single-frame landmark jitter can briefly flip a finger state; taking the mode over the last 7 frames suppresses transient 1-frame glitches.
14. **How are ties handled in `HandCountSmoother`?** If the top vote count is tied and the currently displayed count is one of the tied values, the current count is kept to prevent flickering.
15. **What is the purpose of `MP_COUNT_CHANGE_CONFIRMATIONS = 2`?** It requires the new winning mode to hold for 2 consecutive frames (and reach 60% of the window) before switching, balancing stability and latency.
16. **Why `model_complexity = 0`?** It selects MediaPipe's fastest landmark model, enabling smooth `25+ FPS` execution on CPU without a GPU.
17. **Why do you try `CAP_MSMF`, `CAP_DSHOW`, then `CAP_ANY` on Windows?** Media Foundation (`CAP_MSMF`) generally delivers higher frame rates on modern Windows webcams, while DirectShow (`CAP_DSHOW`) serves as a reliable fallback if MSMF fails to deliver frames.
18. **Why read a test frame inside `CameraDevice.open()` before accepting a backend?** Some drivers report `isOpened() == True` even when frame reads fail or return `None`; testing one read prevents runtime failures later.
19. **How do you ensure the webcam is never left locked on crash?** `main.py` wraps the loop in `try...finally`, calling `tracker.close()`, `camera.release()`, and `cv2.destroyAllWindows()`.
20. **What does `blend_overlay` do and why not use NumPy `+` on `uint8`?** `blend_overlay` uses `cv2.addWeighted` on clipped, same-shape `uint8` BGR regions. Adding `uint8` arrays directly wraps around modulo `256`, creating neon noise artifacts.
21. **Why remove per-frame blur and Pillow full-frame conversions from `ui.py`?** Per-frame Gaussian blur and BGR-to-RGBA Pillow conversions dropped FPS from ~30 to ~11; pre-rendering static overlays and using `cv2.addWeighted` keeps UI drawing under `2 ms`.
22. **Does `ui.py` affect finger detection or counting?** No — `ui.py` is strictly a presentation layer that reads `pose` and `displayed_count` without altering any DIP or landmark logic.
23. **What do the colored straight rays and white skeleton show?** The white skeleton shows all 21-point hand connections; each colored ray connects the base/MCP directly to the tip of a raised finger.
24. **What do keys `q`, `c`, `s`, `m`, `r`, `u` do?** `q` quits, `c` reinitializes the MediaPipe tracker, `s` saves a timestamped screenshot, `m` toggles the `Skin Mask` ROI preview, `r` resets smoothing history, and `u` toggles themes (`Teal Night` / `Gold Noir`).
25. **What is the legacy classical pipeline in `src/` and why keep it?** It implements HSV/YCrCb skin masking, morphology, contours, convex hull, and cosine-rule convexity defects (`angle < 90°`). Keeping it allows direct comparison between classical DIP and landmark-based counting.
26. **Why does `angle < 90°` separate finger gaps from the wrist in convexity defects?** Neighboring extended fingers form an acute V-shaped valley (`< 90°`), while broad palm/wrist bends are obtuse (`>= 90°`).
27. **What are the project's main limitations?** Single-hand only (`MP_MAX_HANDS = 1`), sensitivity to heavy finger occlusion or severe motion blur, and mirrored-selfie thumb assumptions.
28. **How are unit tests run without a physical webcam?** Counting rules take pure normalized landmark tuples, smoothing tests pass integer sequences, and camera/UI tests use mock captures and synthetic NumPy frames.

---

## 4. What If the Examiner Asks Me to Change X?

- **Move or resize the ROI**: Edit `ROI_LEFT_RATIO`, `ROI_RIGHT_RATIO`, `ROI_TOP_RATIO`, and `ROI_BOTTOM_RATIO` in `src/config.py`.
- **Change HSV / YCrCb thresholds (legacy pipeline)**: Edit `HSV_LOWER_DEFAULT`, `HSV_UPPER_DEFAULT`, `YCRCB_LOWER`, and `YCRCB_UPPER` in `src/config.py`.
- **Change finger extension or thumb sensitivity**: Adjust `MP_FINGER_VERTICAL_MARGIN`, `MP_FINGER_EXTENSION_MARGIN`, `MP_THUMB_X_MARGIN`, and `MP_THUMB_EXTENSION_MARGIN` in `src/config.py`.
- **Make count updates faster or smoother**: Change `MP_SMOOTHING_WINDOW`, `MP_COUNT_MODE_MIN_RATIO`, or `MP_COUNT_CHANGE_CONFIRMATIONS` in `src/config.py`.
- **Count both hands (0–10)**: Change `MP_MAX_HANDS = 2` in `src/config.py`, then update `MediaPipeHandTracker.process()` in `src/mediapipe_hands.py` to loop over `zip(results.multi_hand_landmarks, results.multi_handedness)`, return a list of `HandPose` objects, and sum their counts in `main.py`.
- **Change HUD colors, card size, or theme**: Update `THEME` and `UI_LAYOUT` in `src/config.py`.
