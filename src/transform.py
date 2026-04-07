import cv2
import numpy as np


class TransformEngine:
    """Face transformation effects. CPU-based for prototype.

    Architecture note: This is designed as a swappable backend.
    For Jetson deployment, replace with TensorRT/StreamDiffusion-based transforms.
    """

    EFFECTS = ["aged", "ghost", "sketch", "stylize", "emboss", "negative"]

    def __init__(self, effect="aged"):
        self.effect = effect
        self._effect_index = self.EFFECTS.index(effect) if effect in self.EFFECTS else 0

    def set_effect(self, name):
        if name in self.EFFECTS:
            self.effect = name
            self._effect_index = self.EFFECTS.index(name)

    def cycle_effect(self):
        """Cycle to the next effect."""
        self._effect_index = (self._effect_index + 1) % len(self.EFFECTS)
        self.effect = self.EFFECTS[self._effect_index]
        return self.effect

    def transform(self, face_img, intensity=1.0):
        """Apply the current effect to a face image.

        Args:
            face_img: BGR face crop
            intensity: 0.0 (no effect) to 1.0 (full effect), used for progressive morph
        Returns:
            Transformed BGR image, same size as input
        """
        method = getattr(self, f"_fx_{self.effect}", self._fx_aged)
        transformed = method(face_img)

        if intensity < 1.0:
            transformed = cv2.addWeighted(face_img, 1.0 - intensity, transformed, intensity, 0)

        return transformed

    def _fx_aged(self, img):
        """Aging effect: desaturate, increase contrast, add texture."""
        # Desaturate
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= 0.4  # Reduce saturation
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.85, 0, 255)  # Slightly darken
        aged = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # Add warm/sepia tint
        sepia_filter = np.array([[0.272, 0.534, 0.131],
                                  [0.349, 0.686, 0.168],
                                  [0.393, 0.769, 0.189]], dtype=np.float32)
        sepia = cv2.transform(aged, sepia_filter)
        sepia = np.clip(sepia, 0, 255).astype(np.uint8)
        aged = cv2.addWeighted(aged, 0.5, sepia, 0.5, 0)

        # Increase contrast for wrinkle emphasis
        lab = cv2.cvtColor(aged, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0].astype(np.float32)
        l_channel = np.clip((l_channel - 128) * 1.4 + 128, 0, 255)
        lab[:, :, 0] = l_channel.astype(np.uint8)
        aged = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # Add noise for skin texture
        noise = np.random.normal(0, 8, aged.shape).astype(np.float32)
        aged = np.clip(aged.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return aged

    def _fx_ghost(self, img):
        """Ghostly/spectral effect: pale, blue-tinted, high contrast."""
        ghost = img.copy()

        # Extreme desaturation with blue tint
        gray = cv2.cvtColor(ghost, cv2.COLOR_BGR2GRAY)
        ghost = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        blue_tint = np.full_like(ghost, (180, 140, 120), dtype=np.uint8)
        ghost = cv2.addWeighted(ghost, 0.7, blue_tint, 0.3, 0)

        # Boost contrast dramatically
        ghost = cv2.convertScaleAbs(ghost, alpha=1.5, beta=-30)

        # Slight blur for ethereal quality
        ghost = cv2.GaussianBlur(ghost, (3, 3), 0)

        return ghost

    def _fx_sketch(self, img):
        """Pencil sketch effect."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

    def _fx_stylize(self, img):
        """Oil painting / stylization effect."""
        return cv2.stylization(img, sigma_s=60, sigma_r=0.6)

    def _fx_emboss(self, img):
        """Embossed stone/relief effect."""
        kernel = np.array([[-2, -1, 0],
                           [-1,  1, 1],
                           [ 0,  1, 2]], dtype=np.float32)
        embossed = cv2.filter2D(img, -1, kernel) + 128
        return np.clip(embossed, 0, 255).astype(np.uint8)

    def _fx_negative(self, img):
        """Color negative with shifted hues."""
        neg = 255 - img
        hsv = cv2.cvtColor(neg, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + 90) % 180  # Shift hue
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
