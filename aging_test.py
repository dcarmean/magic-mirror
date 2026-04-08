#!/usr/bin/env python3
"""Quick prototype: real AI-based face aging using SD 1.5 + LCM-LoRA.

This is NOT real-time on CPU — expect ~15-60 seconds per frame.
The goal is to see what the actual aging effect looks like.
"""

import time
import sys
import os
import cv2
import numpy as np
from PIL import Image

print("Loading diffusion pipeline (this downloads ~5GB on first run)...")
t_start = time.time()

import torch
from diffusers import AutoPipelineForImage2Image, LCMScheduler

# Use SD 1.5 (smaller than SDXL) with LCM-LoRA for 4-step inference
model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"
lcm_lora_id = "latent-consistency/lcm-lora-sdv1-5"

pipe = AutoPipelineForImage2Image.from_pretrained(
    model_id,
    torch_dtype=torch.float32,  # CPU needs float32
    safety_checker=None,
)
pipe.load_lora_weights(lcm_lora_id)
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.to("cpu")

# Reduce memory usage
pipe.enable_attention_slicing()

print(f"Pipeline loaded in {time.time() - t_start:.0f}s")

# Load a test frame with a face
input_path = "output/burst/frame_010.jpg"
if len(sys.argv) > 1:
    input_path = sys.argv[1]

img = cv2.imread(input_path)
if img is None:
    print(f"Could not load {input_path}")
    sys.exit(1)

# Crop to face region for better results and speed
from src.detector import FaceDetector
detector = FaceDetector(min_detection_confidence=0.3, min_tracking_confidence=0.3)
# Warm up
for f in ["output/burst/frame_008.jpg", "output/burst/frame_009.jpg"]:
    warm = cv2.imread(f)
    if warm is not None:
        detector.detect(warm)

faces = detector.detect(img)
if not faces:
    print("No face detected in input image")
    sys.exit(1)

face = faces[0]
x1, y1, x2, y2 = face.bbox
# Expand bbox for context
pad = int(max(x2 - x1, y2 - y1) * 0.2)
x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
x2, y2 = min(img.shape[1], x2 + pad), min(img.shape[0], y2 + pad)
face_crop = img[y1:y2, x1:x2]

# Convert to PIL and resize to 512x512 (SD native resolution)
face_pil = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
face_pil = face_pil.resize((512, 512), Image.LANCZOS)

os.makedirs("output/aging", exist_ok=True)
face_pil.save("output/aging/input_face.jpg")

# Run aging with different strengths
prompts = [
    ("aged_light", "portrait photo of the same person but 10 years older, slight wrinkles, natural aging", 0.30),
    ("aged_medium", "portrait photo of an elderly person, wrinkles, aged skin, gray hair, same facial features", 0.45),
    ("aged_heavy", "portrait photo of a very old person, deep wrinkles, weathered skin, white hair, age spots", 0.55),
    ("young", "portrait photo of a young person in their 20s, smooth skin, youthful, same facial features", 0.40),
    ("zombie", "portrait photo of a zombie, decaying skin, undead, hollow eyes, same facial structure", 0.50),
]

for name, prompt, strength in prompts:
    print(f"\nGenerating '{name}' (strength={strength})...")
    print(f"  Prompt: {prompt}")
    t0 = time.time()

    result = pipe(
        prompt=prompt,
        image=face_pil,
        num_inference_steps=4,
        strength=strength,
        guidance_scale=1.5,
        generator=torch.Generator().manual_seed(42),
    ).images[0]

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    result.save(f"output/aging/{name}.jpg")

    # Side-by-side comparison
    result_cv = cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
    input_cv = cv2.cvtColor(np.array(face_pil), cv2.COLOR_RGB2BGR)
    compare = np.hstack([input_cv, result_cv])
    cv2.imwrite(f"output/aging/{name}_compare.jpg", compare)

print(f"\nAll done! Results saved to output/aging/")
print("Check the _compare.jpg files for side-by-side views.")
