# Viva Notes

## Modules and Full Pipeline

- `main.py`: Opens a validated camera, fits/mirrors frames, crops the ROI, calls MediaPipe, smooths counts, draws the interface, and handles `q`, `s`, and `r`. A `finally` block closes the tracker, camera, and windows.
- `config.py`: Holds camera resolution/FPS, ROI proportions, MediaPipe confidence thresholds, landmark margins, smoother length, and UI colors.
- `camera.py`: Tries configured indices/backends, requests 30 FPS, and selects only a backend that returns an initial frame.
- `mediapipe_hands.py`: Wraps `mp.solutions.hands.Hands`, converts the 21 normalized landmarks to ROI pixels, classifies raised digits, and stabilizes counts with a seven-frame vote.
- `ui.py`: Draws the thin white ROI, 21-point white skeleton, straight colored MCP-to-tip rays, small joint dots, large colored fingertip dots, and a translucent count/FPS panel.
- `utils.py`: Fits camera frames without aspect-ratio distortion, calculates FPS, and saves timestamped screenshots.
- `tests/test_mediapipe_hand_counter.py`: Tests upright fingers, thumb/handedness, topology validation, graph initialization, and smoothing.
- `tests/test_mediapipe_render.py`: Checks the ROI, fingertip ray/marker, HUD labels, shortcuts, and rendering output.

The full path is: camera frame -> aspect-preserving fit -> mirror -> ROI -> BGR-to-RGB -> MediaPipe Hands -> 21 landmarks -> extension rules -> seven-frame mode -> skeleton/rays/tips/HUD -> display.

## Landmark Concepts

- **21 landmarks:** MediaPipe provides normalized x/y/z coordinates for the wrist, palm joints, finger joints, and fingertips.
- **Four fingers:** Index, middle, ring, and pinky are raised when the fingertip is above its PIP joint and extends farther from the wrist than that joint.
- **Thumb:** The thumb uses MediaPipe handedness to select an outward direction, and distance from the index MCP to distinguish a thumb extended from the palm from one folded across it.
- **Handedness and mirroring:** The app mirrors the camera image before inference. MediaPipe's handedness label is interpreted for this selfie-style mirrored view.
- **Aspect ratio:** Horizontal landmark distances are scaled by ROI width/height so the frame's shape does not bias the geometric tests.
- **Temporal mode:** The mode of the last seven counts suppresses single-frame errors. The previous count wins ties; two confirming frames are required to switch, adding a short response delay.
- **MCP-to-tip ray:** Each raised digit gets one straight colored line from its base/MCP to its tip, overlaid on the complete white hand skeleton.

## Likely Viva Questions

1. **What does the app count?** The number of extended digits on one detected hand, from zero to five.
2. **What is MediaPipe Hands?** A real-time hand landmark pipeline that predicts 21 points for a detected hand.
3. **Why are there 21 landmarks?** They represent the wrist, palm, and three joints/tip along each of five digits.
4. **How are the four fingers detected?** The fingertip must be above the PIP joint and farther from the wrist than the PIP point.
5. **How is the thumb detected?** By outward direction relative to handedness and extension away from the index MCP.
6. **Why use handedness?** The left and right thumb extend in opposite horizontal directions in a mirrored selfie view.
7. **Why mirror the frame?** It makes hand placement natural and aligns the preview with the handedness convention used here.
8. **Why crop an ROI?** It limits inference to the expected hand area and reduces unnecessary processing.
9. **Why preserve aspect ratio?** Stretching would change landmark geometry and distort distances/angles.
10. **What does the white skeleton show?** The connections between the wrist, palm joints, and finger joints.
11. **What are the colored straight lines?** Rays from each raised digit's base/MCP to its fingertip.
12. **Why use distinct tip colors?** They make the counted fingertip locations easy to distinguish in the live preview.
13. **What does the dark panel show?** The stabilized finger count and rolling FPS.
14. **Why smooth counts over seven frames?** It suppresses one-frame landmark glitches while responding within a few frames to a sustained pose change.
15. **How are ties handled?** The previously displayed count is retained when the vote is tied.
16. **What is the cost of smoothing?** A brief delay before displaying a genuinely changed pose.
17. **What happens when no hand is detected?** The current observation is zero and enters the same short count buffer.
18. **Why use model complexity zero?** It is the lightweight MediaPipe option suitable for a real-time webcam loop.
19. **What is handedness output?** MediaPipe's predicted label, `Left` or `Right`, for the detected hand.
20. **How are normalized landmarks converted to pixels?** Multiply normalized x/y by ROI width/height, then add the ROI origin for drawing.
21. **What is the ROI coordinate system?** Landmark pixels are local to the cropped ROI; the UI adds its top-left offset to draw in the full frame.
22. **What do `q`, `s`, and `r` do?** Quit and release resources, save an annotated screenshot, and reset the count history.
23. **How is the camera closed?** The main loop uses `finally` to release the camera and close windows.
24. **How is the MediaPipe graph closed?** The same `finally` block calls the tracker's `close()` method.
25. **What are the main limitations?** Occlusion, fast movement, unusual hand orientation, touching fingers, and one-hand-only tracking can reduce accuracy.
26. **How could both hands be supported?** Set the tracker maximum to two, process both landmark sets independently, and render separate counts.
27. **How can the count change faster?** Reduce the smoothing window or confirmation count in `src/config.py`, accepting more jitter.
28. **How can the count be steadier?** Increase the vote window, accepting more delay after a real pose change.

## If Asked to Change Something

- **Change the ROI:** Adjust `ROI_LEFT_RATIO`, `ROI_RIGHT_RATIO`, `ROI_TOP_RATIO`, and `ROI_BOTTOM_RATIO` in `src/config.py`.
- **Change landmark sensitivity:** Tune `MP_FINGER_VERTICAL_MARGIN`, `MP_FINGER_EXTENSION_MARGIN`, and thumb margins in `src/config.py`.
- **Change temporal response:** Tune `MP_SMOOTHING_WINDOW`, `MP_COUNT_MODE_MIN_RATIO`, and `MP_COUNT_CHANGE_CONFIRMATIONS`.
- **Change model speed/accuracy:** Adjust `MP_MODEL_COMPLEXITY` and the detection/tracking confidence values.
- **Add both hands:** Raise `MP_MAX_HANDS`, then loop over every returned landmark and handedness result rather than only the first.
- **Change overlay colors or dimensions:** Edit the `MP_*` colors, panel settings, and fingertip palette in `src/config.py` and `src/mediapipe_hands.py`.
