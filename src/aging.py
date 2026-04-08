import cv2
import numpy as np
import threading
import time
from PIL import Image


class AgingTransform:
    """Diffusion-based face aging. Runs in a background thread so the UI stays responsive.

    Usage:
        aging = AgingTransform()
        # In your main loop:
        aging.submit(frame, face)       # send a new frame to process
        result = aging.get_result()     # get latest result (or None if not ready)
    """

    PRESETS = {
        "aged_light":  ("portrait photo of the same person but 10 years older, slight wrinkles, natural aging", 0.30),
        "aged_medium": ("portrait photo of an elderly person, wrinkles, aged skin, gray hair, same facial features", 0.45),
        "aged_heavy":  ("portrait photo of a very old person, deep wrinkles, weathered skin, white hair, age spots", 0.55),
        "young":       ("portrait photo of a young person in their 20s, smooth skin, youthful, same facial features", 0.40),
        "zombie_ai":   ("portrait photo of a zombie, decaying skin, undead, hollow eyes, same facial structure", 0.50),
    }

    PRESET_NAMES = list(PRESETS.keys())

    def __init__(self, preset="aged_heavy"):
        self.preset = preset
        self._preset_index = self.PRESET_NAMES.index(preset) if preset in self.PRESET_NAMES else 0
        self._pipe = None
        self._loading = False
        self._loaded = False
        self._lock = threading.Lock()
        self._result = None          # latest completed result (full frame BGR)
        self._result_mask = None     # mask for the result
        self._result_bbox = None     # bbox for positioning
        self._processing = False
        self._last_submit_time = 0
        self._worker_thread = None

    def _load_pipeline(self):
        """Load the diffusion pipeline (heavy, ~10s)."""
        import torch
        from diffusers import AutoPipelineForImage2Image, LCMScheduler

        print("[aging] Loading diffusion pipeline...")
        t0 = time.time()

        pipe = AutoPipelineForImage2Image.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            torch_dtype=torch.float32,
            safety_checker=None,
        )
        pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        pipe.to("cpu")
        pipe.enable_attention_slicing()

        self._pipe = pipe
        self._loaded = True
        print(f"[aging] Pipeline loaded in {time.time() - t0:.0f}s")

    def ensure_loaded(self):
        """Start loading the pipeline in the background if not already loaded."""
        if self._loaded or self._loading:
            return
        self._loading = True
        t = threading.Thread(target=self._load_pipeline, daemon=True)
        t.start()

    def cycle_preset(self):
        """Cycle to next aging preset."""
        self._preset_index = (self._preset_index + 1) % len(self.PRESET_NAMES)
        self.preset = self.PRESET_NAMES[self._preset_index]
        self._result = None  # clear old result for new preset
        return self.preset

    def submit(self, frame, face, mask):
        """Submit a frame for aging. Non-blocking — processes in background."""
        if not self._loaded or self._processing:
            return

        # Don't resubmit too quickly
        now = time.time()
        if now - self._last_submit_time < 2.0:
            return
        self._last_submit_time = now

        self._processing = True
        self._worker_thread = threading.Thread(
            target=self._process, args=(frame.copy(), face, mask.copy()), daemon=True
        )
        self._worker_thread.start()

    def _process(self, frame, face, mask):
        """Background worker: crop face, run diffusion, store result."""
        import torch

        try:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = face.bbox
            pad = int(max(x2 - x1, y2 - y1) * 0.2)
            x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
            x2, y2 = min(w, x2 + pad), min(h, y2 + pad)

            face_crop = frame[y1:y2, x1:x2]
            face_pil = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
            face_pil = face_pil.resize((512, 512), Image.LANCZOS)

            prompt, strength = self.PRESETS[self.preset]

            result = self._pipe(
                prompt=prompt,
                image=face_pil,
                num_inference_steps=4,
                strength=strength,
                guidance_scale=1.5,
                generator=torch.Generator().manual_seed(42),
            ).images[0]

            # Resize result back to face crop size
            result_cv = cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
            result_cv = cv2.resize(result_cv, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LANCZOS4)

            # Place into full frame
            full_result = frame.copy()
            full_result[y1:y2, x1:x2] = result_cv

            with self._lock:
                self._result = full_result
                self._result_bbox = (x1, y1, x2, y2)
                self._result_mask = mask  # freeze the mask from capture time

        except Exception as e:
            print(f"[aging] Error: {e}")
        finally:
            self._processing = False

    def get_result(self):
        """Get the latest aging result. Returns (frame, mask, bbox) or (None, None, None)."""
        with self._lock:
            if self._result is not None:
                return self._result.copy(), self._result_mask.copy(), self._result_bbox
            return None, None, None

    @property
    def is_processing(self):
        return self._processing

    @property
    def is_ready(self):
        return self._loaded and not self._loading

    @property
    def status(self):
        if not self._loading and not self._loaded:
            return "not loaded"
        if self._loading and not self._loaded:
            return "loading model..."
        if self._processing:
            return "generating..."
        if self._result is not None:
            return f"ready [{self.preset}]"
        return "idle"
