import cv2
import numpy as np
import time


class Compositor:
    """Composites transformed face onto black canvas with transitions."""

    def __init__(self, width, height, transition="fade", fade_duration=1.5):
        self.width = width
        self.height = height
        self.transition = transition  # "fade", "snap", "morph"
        self.fade_duration = fade_duration

        self._canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self._transition_start = None
        self._was_active = False
        self._morph_start = None

    def get_transition_alpha(self, is_active):
        """Compute transition alpha based on mode and timing."""
        now = time.time()

        if self.transition == "snap":
            return 1.0 if is_active else 0.0

        if self.transition == "morph":
            if is_active:
                if self._morph_start is None:
                    self._morph_start = now
                elapsed = now - self._morph_start
                # Ramp from 0 to 1 over 5 seconds
                return min(1.0, elapsed / 5.0)
            else:
                self._morph_start = None
                return 0.0

        # Default: fade
        if is_active and not self._was_active:
            self._transition_start = now
        elif not is_active and self._was_active:
            self._transition_start = now

        self._was_active = is_active

        if self._transition_start is None:
            return 1.0 if is_active else 0.0

        elapsed = now - self._transition_start
        progress = min(1.0, elapsed / self.fade_duration)

        if is_active:
            return progress  # Fade in
        else:
            return 1.0 - progress  # Fade out

    def composite(self, transformed_face, mask, bbox, is_active):
        """Composite the transformed face onto a black canvas.

        Args:
            transformed_face: BGR image of transformed face (full frame size)
            mask: float32 mask [0,1] (full frame size)
            bbox: (x1, y1, x2, y2) face bounding box
            is_active: whether gaze is currently active
        Returns:
            BGR frame ready for display (black background + face)
        """
        alpha = self.get_transition_alpha(is_active)

        if alpha <= 0:
            return self._canvas.copy()

        # Apply transition alpha to the mask
        effective_mask = mask * alpha

        # Feather edges
        effective_mask = cv2.GaussianBlur(effective_mask, (21, 21), 0)

        # Composite: only the transformed face on black
        mask_3ch = np.stack([effective_mask] * 3, axis=-1)
        output = (transformed_face.astype(np.float32) * mask_3ch).astype(np.uint8)

        return output

    def add_debug_overlay(self, frame, fps, gaze_ratio, is_active, effect_name):
        """Add debug info text to frame."""
        color = (0, 255, 0) if is_active else (0, 0, 255)
        status = "ACTIVE" if is_active else "IDLE"

        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Gaze: {gaze_ratio:.3f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"State: {status}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Effect: {effect_name}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "E=cycle effect  T=transition  Q=quit", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)

        return frame
