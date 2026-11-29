# Real-Time Finger Counter

Real-time one-hand finger counter using Python, OpenCV, and MediaPipe Hands (`mp.solutions.hands`). The app reads 21 hand landmarks, counts extended digits from 0 to 5, and renders a stable count over live webcam video.

## Features

- MediaPipe Hands landmark tracking with one-hand, lightweight model configuration.
- Counts index/middle/ring/pinky from joint extension and the thumb using handedness-aware palm geometry.
- Seven-frame mode smoothing with tie retention and quick confirmation on pose changes.
- Mirrored webcam fitted to 640 x 480 without aspect-ratio distortion.
- White ROI, white hand skeleton, straight colored MCP-to-tip rays, colored fingertip circles, and small joint dots.
- Translucent dark `FINGERS COUNTED` / `FPS` panel.
- `q` quit, `s` screenshot, `r` reset.

## Folder Structure

```text
finger_counter/
├── main.py
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── camera.py
│   ├── mediapipe_hands.py
│   ├── ui.py
│   ├── utils.py
│   ├── calibration.py              # Legacy classical-pipeline helper
│   ├── preprocessing.py            # Legacy classical-pipeline helper
│   ├── hand_detector.py            # Legacy classical-pipeline helper
│   └── finger_counter.py           # Legacy pure geometry/smoothing module
├── tests/
│   ├── test_finger_counter.py
│   ├── test_cv_pipeline.py
│   ├── test_gesture_shapes.py
│   ├── test_main.py
│   ├── test_mediapipe_hand_counter.py
│   └── test_mediapipe_render.py
├── docs/
│   ├── generate_diagrams.py
│   ├── workflow_diagram.png
│   ├── pipeline_stages.png
│   ├── REPORT_DRAFT.md
│   └── VIVA_NOTES.md
└── screenshots/
```

## Installation

Use Python 3.10 or newer. MediaPipe 0.10.21 is pinned because it includes the requested `mp.solutions.hands` API. From this `finger_counter` directory:

```powershell
python -m venv .venv
```

Activate the environment and install dependencies:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS or Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

## Run

From the project directory, with a webcam available:

```powershell
python main.py
```

The app tries camera indices 0, 1, and 2 and requests 30 FPS where supported. On Windows it tries Media Foundation first, then DirectShow, then the default backend; this order was chosen because Media Foundation measured faster on the test webcam. If the camera cannot be opened, the application prints a clear error and exits without leaving a camera resource open.

## Controls

| Key | Action |
| --- | --- |
| `q` | Quit and release the camera |
| `c` | Reinitialize the MediaPipe hand tracker |
| `s` | Save the annotated frame under `screenshots/` |
| `m` | Toggle the plain `Skin Mask` ROI preview window |
| `r` | Reset the temporal count history |
| `u` | Switch between `Teal Night` and `Gold Noir` themes |

## Best Results

- Use one hand at a time, palm facing the camera, with fingers separated inside the white ROI.
- Use even light, avoid motion blur, and keep the full hand visible.
- Hold the hand upright for the most reliable finger-joint comparison; thumb extension uses the handedness estimate.

## Testing and Figures

Run the unit tests from this directory:

```powershell
python -m pytest -q
```

Regenerate both documentation images with:

```powershell
python docs/generate_diagrams.py
```

The pipeline-stage figure is a synthetic illustration of the processing stages, not a captured webcam result. Add actual app screenshots to `screenshots/` before submitting measured results.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Camera does not open or returns no frames | Close other camera applications, allow OS camera permissions, reconnect the camera, then try changing `CAMERA_INDEXES` in `src/config.py`. A backend is selected only after its first valid frame. |
| No hand detected | Keep the hand fully inside the ROI, improve even lighting, and reduce motion blur. |
| Thumb count is incorrect | Show the palm to the camera and keep the thumb visibly separated from the palm. |
| Count changes slowly | The seven-frame mode suppresses single-frame errors; change `MP_SMOOTHING_WINDOW` in `src/config.py` for a faster/slower response. |

## Limitations

The current UI supports one hand. Severe occlusion, unusual hand orientation, fast motion, and fingers pressed tightly together can still reduce landmark accuracy. MediaPipe's handedness-aware thumb rule assumes a mirrored selfie view, which the app provides.