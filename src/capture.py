import cv2
import time


class Camera:
    """USB webcam capture using MJPG codec (required for usbipd bridge)."""

    def __init__(self, device=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(device)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {device}")

        # Read actual resolution
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("Failed to read initial frame")
        self.height, self.width = frame.shape[:2]
        print(f"Camera initialized: {self.width}x{self.height}")

    def read(self):
        """Returns (success, frame) tuple."""
        return self.cap.read()

    def release(self):
        self.cap.release()
