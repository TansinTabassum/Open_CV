"""Run the MediaPipe Hands real-time finger counter."""

from __future__ import annotations

import cv2

from src import config
from src.camera import open_camera
from src.mediapipe_hands import HAND_CONNECTIONS, HandCountSmoother, MediaPipeHandTracker
from src.ui import draw_mediapipe_hand_counter, roi_bounds
from src.utils import FPSCounter, fit_frame, save_screenshot


def main() -> int:
    """Open the webcam and process frames until the user presses q."""
    try:
        camera = open_camera()
    except RuntimeError as error:
        print(f"Camera error: {error}")
        return 1

    tracker: MediaPipeHandTracker | None = None
    smoother = HandCountSmoother()
    fps_counter = FPSCounter()

    try:
        tracker = MediaPipeHandTracker()
        cv2.namedWindow(config.WINDOW_MAIN, cv2.WINDOW_NORMAL)
        while True:
            try:
                frame = camera.read()
            except RuntimeError as error:
                print(f"Camera read error: {error}")
                break

            frame = fit_frame(frame, config.FRAME_WIDTH, config.FRAME_HEIGHT)
            frame = cv2.flip(frame, 1)
            x1, y1, x2, y2 = roi_bounds(frame.shape)
            roi = frame[y1:y2, x1:x2]

            pose = tracker.process(roi)
            observed_count = pose.count if pose is not None else 0
            displayed_count = smoother.update(observed_count)

            fps = fps_counter.update()
            display = draw_mediapipe_hand_counter(
                frame,
                (x1, y1, x2, y2),
                pose,
                displayed_count,
                fps,
                HAND_CONNECTIONS,
            )
            cv2.imshow(config.WINDOW_MAIN, display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord("s"):
                try:
                    print(f"Screenshot saved: {save_screenshot(display)}")
                except OSError as error:
                    print(f"Screenshot error: {error}")
            elif key == ord("r"):
                smoother.reset()
                print("Finger count history reset")
    except cv2.error as error:
        print(f"OpenCV application error: {error}")
        return 1
    finally:
        if tracker is not None:
            tracker.close()
        camera.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())