import numpy as np
import time


class GazeDetector:
    """Detects if the viewer is looking directly at the camera/mirror."""

    def __init__(self, threshold=0.28, sustain_time=0.5):
        self.threshold = threshold  # Max iris offset ratio to count as "direct gaze"
        self.sustain_time = sustain_time  # Seconds of sustained gaze before activation
        self._gaze_start = None
        self._active = False

    def compute_gaze_ratio(self, face):
        """Compute how centered the iris is within the eye. 0 = centered, 1 = extreme."""
        ratios = []
        for iris, inner, outer in [
            (face.left_iris, face.left_eye_inner, face.left_eye_outer),
            (face.right_iris, face.right_eye_inner, face.right_eye_outer),
        ]:
            eye_width = np.linalg.norm(outer - inner)
            if eye_width < 1:
                continue
            eye_center = (inner + outer) / 2
            offset = np.linalg.norm(iris - eye_center)
            ratios.append(offset / eye_width)
        return np.mean(ratios) if ratios else 1.0

    def is_looking(self, face):
        """Returns True if gaze ratio is below threshold (looking at camera)."""
        ratio = self.compute_gaze_ratio(face)
        return ratio < self.threshold

    def update(self, face):
        """Update state machine. Returns (is_active, gaze_ratio)."""
        if face is None:
            self._gaze_start = None
            self._active = False
            return False, 1.0

        ratio = self.compute_gaze_ratio(face)
        looking = ratio < self.threshold

        if looking:
            if self._gaze_start is None:
                self._gaze_start = time.time()
            elapsed = time.time() - self._gaze_start
            if elapsed >= self.sustain_time:
                self._active = True
        else:
            self._gaze_start = None
            self._active = False

        return self._active, ratio

    @property
    def active(self):
        return self._active
