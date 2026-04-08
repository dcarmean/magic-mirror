import cv2
import numpy as np
import mediapipe as mp


class FaceSegmenter:
    """MediaPipe Selfie Segmentation for isolating face pixels."""

    def __init__(self, model_selection=1):
        self.segmenter = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=model_selection
        )

    def segment(self, frame, face=None):
        """Returns a float mask [0,1] of the person/face region."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.segmenter.process(rgb)
        mask = results.segmentation_mask  # float32, 0-1

        # If we have face landmarks, combine with face oval for tighter mask
        if face is not None:
            oval_mask = face.get_face_oval_mask().astype(np.float32) / 255.0
            # Extend the oval upward to capture full head/hair/crown
            # Dilate upward only: shift the kernel anchor to the bottom
            # so dilation expands upward, not downward
            kernel_w, kernel_h = 35, 80
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_w, kernel_h))
            # Anchor at top of kernel = expand downward in image = upward on head
            oval_mask = cv2.dilate(oval_mask, kernel, anchor=(kernel_w // 2, 0))
            # Small symmetric dilation for ears/sides
            kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 15))
            oval_mask = cv2.dilate(oval_mask, kernel_small)
            mask = mask * oval_mask

        return mask

    def apply_mask(self, frame, mask, feather_radius=11):
        """Apply segmentation mask with edge feathering."""
        if feather_radius > 0:
            mask = cv2.GaussianBlur(mask, (feather_radius * 2 + 1, feather_radius * 2 + 1), 0)
        mask_3ch = np.stack([mask] * 3, axis=-1)
        return (frame.astype(np.float32) * mask_3ch).astype(np.uint8)
