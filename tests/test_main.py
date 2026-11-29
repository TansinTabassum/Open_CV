"""Application startup and cleanup regressions."""

from unittest.mock import patch

import cv2

import main


class FakeCamera:
    """Minimal camera double to verify startup cleanup."""

    def __init__(self) -> None:
        self.released = False

    def release(self) -> None:
        self.released = True


def test_camera_is_released_when_window_creation_fails() -> None:
    camera = FakeCamera()
    with patch("main.open_camera", return_value=camera):
        with patch(
            "main.cv2.namedWindow",
            side_effect=cv2.error("simulated GUI initialization failure"),
        ):
            with patch("main.cv2.destroyAllWindows"):
                assert main.main() == 1

    assert camera.released
