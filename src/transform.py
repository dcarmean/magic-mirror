import cv2
import numpy as np

# MediaPipe landmark indices for specific features
# Lips outer ring
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
# Lips inner ring (mouth opening)
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
# Left eye contour
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
# Right eye contour
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
# Nose bridge and tip
NOSE = [6, 197, 195, 5, 4, 1, 19, 94, 2]
# Forehead top points
FOREHEAD = [10, 338, 297, 332, 284, 251, 389]
# Jawline
JAWLINE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
           397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
           172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
# Left iris
LEFT_IRIS = [468, 469, 470, 471, 472]
# Right iris
RIGHT_IRIS = [473, 474, 475, 476, 477]


class TransformEngine:
    """Face transformation effects — includes landmark-driven monster effects.

    Architecture note: This is designed as a swappable backend.
    For Jetson deployment, replace with TensorRT/StreamDiffusion-based transforms.
    """

    EFFECTS = [
        "aged", "ghost", "sketch", "stylize", "emboss", "negative",
        "demon", "skull", "glitch", "melt", "void", "xray",
    ]

    def __init__(self, effect="aged"):
        self.effect = effect
        self._effect_index = self.EFFECTS.index(effect) if effect in self.EFFECTS else 0
        self._melt_accum = None  # persistent state for melt effect

    def set_effect(self, name):
        if name in self.EFFECTS:
            self.effect = name
            self._effect_index = self.EFFECTS.index(name)
            self._melt_accum = None

    def cycle_effect(self):
        """Cycle to the next effect."""
        self._effect_index = (self._effect_index + 1) % len(self.EFFECTS)
        self.effect = self.EFFECTS[self._effect_index]
        self._melt_accum = None
        return self.effect

    def transform(self, face_img, intensity=1.0, face=None):
        """Apply the current effect to a face image.

        Args:
            face_img: BGR full frame
            intensity: 0.0 (no effect) to 1.0 (full effect)
            face: FaceResult with landmarks (required for landmark-driven effects)
        Returns:
            Transformed BGR image, same size as input
        """
        method = getattr(self, f"_fx_{self.effect}", self._fx_aged)

        # Landmark-driven effects get the face object
        if face is not None and self.effect in ("demon", "skull", "glitch", "melt", "void", "xray"):
            transformed = method(face_img, face)
        else:
            transformed = method(face_img)

        if intensity < 1.0:
            transformed = cv2.addWeighted(face_img, 1.0 - intensity, transformed, intensity, 0)

        return transformed

    # ── Helper methods ──

    def _pts(self, face, indices):
        """Get 2D landmark points as int array."""
        return face.landmarks[indices, :2].astype(np.int32)

    def _draw_glow(self, img, center, radius, color, intensity=1.0):
        """Draw a glowing circle with falloff."""
        overlay = img.copy()
        for r in range(radius, 0, -2):
            alpha = (1.0 - r / radius) * 0.3 * intensity
            cv2.circle(overlay, tuple(center.astype(int)), r, color, -1)
        cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)

    # ── Original effects (no landmarks needed) ──

    def _fx_aged(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= 0.4
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.85, 0, 255)
        aged = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        sepia_filter = np.array([[0.272, 0.534, 0.131],
                                  [0.349, 0.686, 0.168],
                                  [0.393, 0.769, 0.189]], dtype=np.float32)
        sepia = cv2.transform(aged, sepia_filter)
        sepia = np.clip(sepia, 0, 255).astype(np.uint8)
        aged = cv2.addWeighted(aged, 0.5, sepia, 0.5, 0)
        lab = cv2.cvtColor(aged, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0].astype(np.float32)
        l_channel = np.clip((l_channel - 128) * 1.4 + 128, 0, 255)
        lab[:, :, 0] = l_channel.astype(np.uint8)
        aged = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        noise = np.random.normal(0, 8, aged.shape).astype(np.float32)
        aged = np.clip(aged.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return aged

    def _fx_ghost(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ghost = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        blue_tint = np.full_like(ghost, (180, 140, 120), dtype=np.uint8)
        ghost = cv2.addWeighted(ghost, 0.7, blue_tint, 0.3, 0)
        ghost = cv2.convertScaleAbs(ghost, alpha=1.5, beta=-30)
        ghost = cv2.GaussianBlur(ghost, (3, 3), 0)
        return ghost

    def _fx_sketch(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

    def _fx_stylize(self, img):
        return cv2.stylization(img, sigma_s=60, sigma_r=0.6)

    def _fx_emboss(self, img):
        kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
        embossed = cv2.filter2D(img, -1, kernel) + 128
        return np.clip(embossed, 0, 255).astype(np.uint8)

    def _fx_negative(self, img):
        neg = 255 - img
        hsv = cv2.cvtColor(neg, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + 90) % 180
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # ── Landmark-driven monster effects ──

    def _fx_demon(self, img, face):
        """Demon: glowing red/yellow eyes, huge fangs, darkened skin, veins, warped."""
        out = img.copy().astype(np.float32)
        h, w = img.shape[:2]

        # Darken and shift skin to deep crimson-black
        out[:, :, 0] *= 0.15  # crush blue hard
        out[:, :, 1] *= 0.15  # crush green hard
        out[:, :, 2] = np.clip(out[:, :, 2] * 1.5 + 40, 0, 255)  # boost red
        out = out.astype(np.uint8)

        # Extreme contrast — makes face look gaunt and bony
        out = cv2.convertScaleAbs(out, alpha=2.0, beta=-60)

        # Thick veins across the face
        oval_pts = self._pts(face, JAWLINE)
        vein_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(vein_mask, oval_pts, 255)
        noise = np.random.randint(0, 255, (h, w), dtype=np.uint8)
        noise = cv2.GaussianBlur(noise, (5, 5), 0)
        veins = cv2.Canny(noise, 60, 140)
        veins = cv2.dilate(veins, np.ones((3, 3), np.uint8))
        veins = cv2.bitwise_and(veins, vein_mask)
        # Dark black-red veins
        out[veins > 0] = [0, 0, 50]

        # MASSIVE glowing eyes — fill the entire eye area
        for iris_idx, eye_idx in [(LEFT_IRIS, LEFT_EYE), (RIGHT_IRIS, RIGHT_EYE)]:
            iris_center = face.landmarks[iris_idx[0], :2].astype(int)
            eye_pts = self._pts(face, eye_idx)
            eye_w = np.ptp(eye_pts[:, 0])
            eye_h = np.ptp(eye_pts[:, 1])
            eye_center = eye_pts.mean(axis=0).astype(int)

            # Black out entire eye socket area
            socket_axes = (int(eye_w * 0.7), int(eye_h * 1.3))
            cv2.ellipse(out, tuple(eye_center), socket_axes, 0, 0, 360, (0, 0, 0), -1)

            # Large outer glow (yellow-orange)
            glow_r = int(eye_w * 0.6)
            glow = out.copy()
            cv2.circle(glow, tuple(iris_center), glow_r, (0, 80, 255), -1)
            cv2.addWeighted(glow, 0.4, out, 0.6, 0, out)

            # Inner bright yellow-white core following iris
            core_r = max(int(eye_w * 0.22), 3)
            cv2.circle(out, tuple(iris_center), core_r + 2, (0, 120, 255), -1)
            cv2.circle(out, tuple(iris_center), core_r, (0, 200, 255), -1)
            # White-hot center pupil
            cv2.circle(out, tuple(iris_center), max(core_r // 2, 2), (100, 255, 255), -1)

        # BIG fangs extending well past the chin
        mouth_h = int(np.linalg.norm(face.landmarks[13, :2] - face.landmarks[14, :2]))
        fang_len = max(mouth_h * 4, 25)  # very long fangs
        fang_width = max(int(mouth_h * 0.8), 5)

        for canine_pos in [
            face.landmarks[49, :2].astype(int),
            face.landmarks[279, :2].astype(int),
        ]:
            tip = canine_pos + np.array([0, fang_len])
            left = canine_pos + np.array([-fang_width, 0])
            right = canine_pos + np.array([fang_width, 0])
            pts = np.array([left, right, tip], dtype=np.int32)
            cv2.fillPoly(out, [pts], (200, 220, 255))
            cv2.polylines(out, [pts], True, (50, 50, 80), 1)
            # Blood drip from fang tips
            for drip in range(3):
                drip_start = tip + np.array([np.random.randint(-2, 3), 0])
                drip_end = drip_start + np.array([0, np.random.randint(5, 15)])
                cv2.line(out, tuple(drip_start), tuple(drip_end), (0, 0, 180), 2)

        return out

    def _fx_skull(self, img, face):
        """Skull: deep black eye sockets, nose cavity, grinning teeth, cracked bone."""
        h, w = img.shape[:2]

        # Extreme bone-white with high contrast
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.convertScaleAbs(gray, alpha=2.5, beta=-100)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        bone_tint = np.full_like(out, (200, 225, 240), dtype=np.uint8)
        out = cv2.addWeighted(out, 0.6, bone_tint, 0.4, 0)

        # Deepen shadows around cheekbones and temples
        nose_bridge = face.landmarks[6, :2].astype(int)
        for cheek_idx in [234, 454]:  # left and right temple
            cheek = face.landmarks[cheek_idx, :2].astype(int)
            cv2.ellipse(out, tuple(cheek), (20, 30), 0, 0, 360, (40, 35, 30), -1)
        # Blur the shadows
        shadow_mask = np.zeros((h, w), dtype=np.uint8)
        for cheek_idx in [234, 454]:
            cheek = face.landmarks[cheek_idx, :2].astype(int)
            cv2.ellipse(shadow_mask, tuple(cheek), (25, 35), 0, 0, 360, 255, -1)
        shadow_mask = cv2.GaussianBlur(shadow_mask, (21, 21), 0)
        shadow_3ch = np.stack([shadow_mask]*3, axis=-1).astype(np.float32) / 255.0
        dark = np.full_like(out, (30, 25, 20), dtype=np.uint8)
        out = (out.astype(np.float32) * (1 - shadow_3ch * 0.6) + dark.astype(np.float32) * shadow_3ch * 0.6).astype(np.uint8)

        # HUGE black eye sockets with gradient edges
        for eye_idx in [LEFT_EYE, RIGHT_EYE]:
            eye_pts = self._pts(face, eye_idx)
            center = eye_pts.mean(axis=0).astype(int)
            eye_w = np.ptp(eye_pts[:, 0])
            eye_h = np.ptp(eye_pts[:, 1])
            # Very large sockets
            axes = (int(eye_w * 0.9), int(eye_h * 2.0))
            # Gradient: dark edge ring
            cv2.ellipse(out, tuple(center), (axes[0]+4, axes[1]+4), 0, 0, 360, (25, 20, 15), -1)
            # Pure black interior
            cv2.ellipse(out, tuple(center), axes, 0, 0, 360, (2, 2, 2), -1)

        # Large nose cavity — heart-shaped hole
        nose_tip = face.landmarks[4, :2].astype(int)
        nose_left = face.landmarks[98, :2].astype(int)
        nose_right = face.landmarks[327, :2].astype(int)
        nose_bridge_pt = face.landmarks[6, :2].astype(int)
        nose_center = ((nose_left + nose_right) // 2)
        # Two overlapping circles for nostrils + triangle
        nostril_r = max(int(np.linalg.norm(nose_left - nose_right) * 0.25), 4)
        cv2.circle(out, tuple(nose_left), nostril_r, (5, 5, 5), -1)
        cv2.circle(out, tuple(nose_right), nostril_r, (5, 5, 5), -1)
        # Bridge cavity
        tri = np.array([nose_left, nose_right, nose_center - np.array([0, nostril_r*2])], dtype=np.int32)
        cv2.fillPoly(out, [tri], (5, 5, 5))
        cv2.polylines(out, [tri], True, (35, 30, 25), 1)

        # Grinning teeth — black mouth with clear individual teeth
        mouth_outer = self._pts(face, LIPS_OUTER)
        mouth_inner = self._pts(face, LIPS_INNER)
        mouth_x_min = mouth_outer[:, 0].min()
        mouth_x_max = mouth_outer[:, 0].max()
        mouth_y_min = mouth_outer[:, 1].min()
        mouth_y_max = mouth_outer[:, 1].max()
        mouth_w = mouth_x_max - mouth_x_min
        mouth_h_px = mouth_y_max - mouth_y_min

        # Expand mouth area for skull grin
        expand = int(mouth_h_px * 0.4)
        grin_y_min = mouth_y_min - expand
        grin_y_max = mouth_y_max + expand

        # Black background for entire mouth region
        cv2.rectangle(out, (mouth_x_min - 2, grin_y_min), (mouth_x_max + 2, grin_y_max), (5, 5, 5), -1)

        # Draw teeth as separate white rectangles with gaps
        num_teeth = 12
        tooth_w = mouth_w // num_teeth
        gap = max(1, tooth_w // 5)
        for i in range(num_teeth):
            x = mouth_x_min + i * tooth_w
            # Upper teeth
            cv2.rectangle(out, (x + gap, grin_y_min + 2), (x + tooth_w - gap, grin_y_min + (grin_y_max - grin_y_min) // 2 - 1),
                          (210, 215, 225), -1)
            cv2.rectangle(out, (x + gap, grin_y_min + 2), (x + tooth_w - gap, grin_y_min + (grin_y_max - grin_y_min) // 2 - 1),
                          (40, 40, 40), 1)
            # Lower teeth
            cv2.rectangle(out, (x + gap, grin_y_min + (grin_y_max - grin_y_min) // 2 + 1), (x + tooth_w - gap, grin_y_max - 2),
                          (210, 215, 225), -1)
            cv2.rectangle(out, (x + gap, grin_y_min + (grin_y_max - grin_y_min) // 2 + 1), (x + tooth_w - gap, grin_y_max - 2),
                          (40, 40, 40), 1)

        # Dark line between upper and lower teeth
        mid_y = grin_y_min + (grin_y_max - grin_y_min) // 2
        cv2.line(out, (mouth_x_min, mid_y), (mouth_x_max, mid_y), (2, 2, 2), 2)

        # Cracks radiating from features
        for _ in range(15):
            origin_idx = np.random.choice([6, 1, 4, 152])  # nose bridge, nose, chin
            origin = face.landmarks[origin_idx, :2].astype(int) + np.random.randint(-10, 10, 2)
            angle = np.random.uniform(0, 2 * np.pi)
            length = np.random.randint(15, 60)
            end = origin + np.array([np.cos(angle) * length, np.sin(angle) * length]).astype(int)
            # Jagged crack with midpoint offset
            mid = (origin + end) // 2 + np.random.randint(-5, 5, 2)
            cv2.line(out, tuple(origin), tuple(mid), (35, 30, 25), np.random.choice([1, 2]))
            cv2.line(out, tuple(mid), tuple(end), (35, 30, 25), 1)

        return out

    def _fx_glitch(self, img, face):
        """Glitch horror: RGB channel tear, scanlines, face fragmentation."""
        h, w = img.shape[:2]
        out = img.copy()

        # RGB channel separation — shift channels based on face position
        face_center = face.landmarks[1, :2]  # nose bridge
        shift_x = int((face_center[0] / w - 0.5) * 30)

        b, g, r = cv2.split(out)
        # Shift red channel right, blue channel left
        M_r = np.float32([[1, 0, shift_x + 8], [0, 1, 3]])
        M_b = np.float32([[1, 0, -shift_x - 8], [0, 1, -3]])
        r = cv2.warpAffine(r, M_r, (w, h))
        b = cv2.warpAffine(b, M_b, (w, h))
        out = cv2.merge([b, g, r])

        # Scanlines
        for y in range(0, h, 3):
            out[y, :] = (out[y, :].astype(np.float32) * 0.5).astype(np.uint8)

        # Random horizontal slice displacement using face landmarks
        eye_y = int(face.landmarks[159, 1])  # left eye top
        mouth_y = int(face.landmarks[17, 1])  # bottom lip

        # Tear slices around the eyes and mouth
        for y_center in [eye_y, mouth_y]:
            slice_h = np.random.randint(5, 20)
            y_start = max(0, y_center - slice_h)
            y_end = min(h, y_center + slice_h)
            shift = np.random.randint(-25, 25)
            M_slice = np.float32([[1, 0, shift], [0, 1, 0]])
            strip = out[y_start:y_end]
            out[y_start:y_end] = cv2.warpAffine(strip, M_slice, (w, y_end - y_start))

        # Random block corruption
        for _ in range(5):
            bw = np.random.randint(10, 40)
            bh = np.random.randint(3, 12)
            bx = np.random.randint(0, max(1, w - bw))
            by = np.random.randint(0, max(1, h - bh))
            src_x = np.random.randint(0, max(1, w - bw))
            out[by:by+bh, bx:bx+bw] = out[by:by+bh, src_x:src_x+bw]

        # Boost green for that digital horror look
        out[:, :, 1] = np.clip(out[:, :, 1].astype(np.float32) * 1.3, 0, 255).astype(np.uint8)

        return out

    def _fx_melt(self, img, face):
        """Melting face: pixels drip downward from face, progressively worsening."""
        h, w = img.shape[:2]
        out = img.copy()

        # Initialize or grow melt accumulator
        if self._melt_accum is None or self._melt_accum.shape != (w,):
            self._melt_accum = np.zeros(w, dtype=np.float32)

        # Get face region
        x1, y1, x2, y2 = face.bbox
        # Increase melt in the face region
        self._melt_accum[x1:x2] += np.random.uniform(0.5, 2.0, x2 - x1)
        # Cap max melt
        self._melt_accum = np.clip(self._melt_accum, 0, h * 0.6)

        # Apply melt: shift columns downward by their melt amount
        for x in range(x1, min(x2, w)):
            shift = int(self._melt_accum[x])
            if shift > 0:
                col = out[:, x].copy()
                # Shift the column down
                out[shift:, x] = col[:h - shift]
                # Stretch the top pixels to fill the gap (creates drip effect)
                if shift < h:
                    for fill_y in range(min(shift, h)):
                        src_y = min(fill_y * 2, h - 1)
                        out[fill_y, x] = col[src_y]

        # Color distortion — shift toward sickly yellow-green as it melts
        max_melt = self._melt_accum[x1:x2].mean() if x2 > x1 else 0
        melt_ratio = min(1.0, max_melt / (h * 0.3))
        if melt_ratio > 0.1:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 0] = hsv[:, :, 0] * (1 - melt_ratio * 0.5) + 25 * melt_ratio
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1 + melt_ratio * 0.5), 0, 255)
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        return out

    def _fx_void(self, img, face):
        """Void: massive black hole eyes/mouth, dark ink tendrils, crumbling face."""
        h, w = img.shape[:2]
        out = img.copy()

        # Nearly black and white, very dark
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= 0.05  # kill all color
        hsv[:, :, 2] *= 0.35  # very dark
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        out = cv2.convertScaleAbs(out, alpha=1.8, beta=-30)

        # HUGE void eyes — swallow most of the upper face
        for eye_idx, iris_idx in [(LEFT_EYE, LEFT_IRIS), (RIGHT_EYE, RIGHT_IRIS)]:
            eye_pts = self._pts(face, eye_idx)
            iris_center = face.landmarks[iris_idx[0], :2].astype(int)
            eye_w = np.ptp(eye_pts[:, 0])
            eye_h = np.ptp(eye_pts[:, 1])

            # Massive black voids
            axes = (int(eye_w * 1.0), int(eye_h * 2.5))
            cv2.ellipse(out, tuple(iris_center), axes, 0, 0, 360, (0, 0, 0), -1)

            # Tiny white pinpoint — the unsettling part
            cv2.circle(out, tuple(iris_center), 1, (180, 180, 180), -1)

            # Dark ink tendrils bleeding out from the void
            for angle in range(0, 360, 15):
                rad = np.radians(angle + np.random.randint(-10, 10))
                length = np.random.randint(int(eye_w * 0.8), int(eye_w * 2.5))
                # Jagged tendril with multiple segments
                pts = [iris_center.copy()]
                pos = iris_center.astype(np.float64).copy()
                seg_len = length / 5
                for _ in range(5):
                    pos += np.array([np.cos(rad) * seg_len + np.random.randint(-4, 5),
                                     np.sin(rad) * seg_len + np.random.randint(-4, 5)])
                    pts.append(pos.astype(int).copy())
                for j in range(len(pts) - 1):
                    thickness = max(1, 3 - j)
                    cv2.line(out, tuple(pts[j]), tuple(pts[j+1]), (3, 3, 3), thickness)

        # Screaming void mouth — tall stretched black oval
        mouth_pts = self._pts(face, LIPS_OUTER)
        mouth_center = mouth_pts.mean(axis=0).astype(int)
        mouth_w = np.ptp(mouth_pts[:, 0])
        mouth_h = np.ptp(mouth_pts[:, 1])
        axes = (int(mouth_w * 0.55), int(mouth_h * 3.0))
        cv2.ellipse(out, tuple(mouth_center), axes, 0, 0, 360, (0, 0, 0), -1)
        # Tendrils from mouth too
        for angle in range(160, 380, 20):
            rad = np.radians(angle)
            length = np.random.randint(10, 35)
            end = mouth_center + np.array([np.cos(rad) * length, np.sin(rad) * length]).astype(int)
            cv2.line(out, tuple(mouth_center), tuple(end), (3, 3, 3), np.random.choice([1, 2]))

        # Deep cracks across entire face
        nose = face.landmarks[1, :2].astype(int)
        for _ in range(20):
            origin_idx = np.random.choice([1, 4, 6, 152, 10, 234, 454])
            start = face.landmarks[origin_idx, :2].astype(int) + np.random.randint(-8, 8, 2)
            angle = np.random.uniform(0, 2 * np.pi)
            length = np.random.randint(25, 100)
            # Multi-segment jagged crack
            pos = start.astype(np.float64).copy()
            for _ in range(4):
                next_pos = pos + np.array([np.cos(angle) * length/4 + np.random.randint(-6, 7),
                                           np.sin(angle) * length/4 + np.random.randint(-6, 7)])
                cv2.line(out, tuple(pos.astype(int)), tuple(next_pos.astype(int)),
                         (5, 5, 5), np.random.choice([1, 2, 3]))
                pos = next_pos

        return out

    def _fx_xray(self, img, face):
        """X-ray / thermal skull: inverted luminance, bone structure emphasized."""
        h, w = img.shape[:2]

        # Invert and boost to get x-ray look
        inv = 255 - img
        gray = cv2.cvtColor(inv, cv2.COLOR_BGR2GRAY)
        # Harsh contrast to emphasize bone
        gray = cv2.convertScaleAbs(gray, alpha=2.0, beta=-60)

        # Apply blue-cyan false color (like medical imaging)
        out = np.zeros_like(img)
        out[:, :, 0] = np.clip(gray.astype(np.float32) * 1.2, 0, 255).astype(np.uint8)  # blue
        out[:, :, 1] = np.clip(gray.astype(np.float32) * 0.8, 0, 255).astype(np.uint8)  # green
        out[:, :, 2] = np.clip(gray.astype(np.float32) * 0.2, 0, 255).astype(np.uint8)  # red

        # Draw skeletal structure using landmarks
        # Skull outline
        jaw_pts = self._pts(face, JAWLINE)
        cv2.polylines(out, [jaw_pts], True, (200, 255, 200), 1)

        # Eye sockets
        for eye_idx in [LEFT_EYE, RIGHT_EYE]:
            eye_pts = self._pts(face, eye_idx)
            cv2.polylines(out, [eye_pts], True, (180, 255, 180), 1)
            center = eye_pts.mean(axis=0).astype(int)
            eye_w = np.ptp(eye_pts[:, 0])
            cv2.ellipse(out, tuple(center), (int(eye_w * 0.5), int(eye_w * 0.4)),
                        0, 0, 360, (150, 220, 150), 1)

        # Nose cavity
        nose_pts = self._pts(face, NOSE)
        cv2.polylines(out, [nose_pts], False, (180, 255, 180), 1)

        # Teeth / jaw
        mouth_pts = self._pts(face, LIPS_OUTER)
        cv2.polylines(out, [mouth_pts], True, (180, 255, 180), 1)
        inner = self._pts(face, LIPS_INNER)
        cv2.polylines(out, [inner], True, (150, 200, 150), 1)

        return out
