#!/usr/bin/env python3
"""Magic Mirror - Real-Time Face Transformation Pipeline

Usage:
    python3 main.py                  # Live mode (requires display / X11)
    python3 main.py --headless       # Headless: process frames, save output
    python3 main.py --headless -n 20 # Process 20 frames
    python3 main.py --effect ghost   # Start with a specific effect
    python3 main.py --transition snap # Transition mode: fade, snap, morph

Controls (live mode):
    E - Cycle through effects
    T - Cycle through transitions
    D - Toggle debug overlay
    Q - Quit
"""

import argparse
import time
import sys
import os
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
import cv2
import numpy as np

from src.capture import Camera
from src.detector import FaceDetector
from src.gaze import GazeDetector
from src.segmentation import FaceSegmenter
from src.transform import TransformEngine
from src.compositor import Compositor
from src.aging import AgingTransform


def parse_args():
    p = argparse.ArgumentParser(description="Magic Mirror Pipeline")
    p.add_argument("--device", type=int, default=0, help="Camera device index")
    p.add_argument("--width", type=int, default=640, help="Capture width")
    p.add_argument("--height", type=int, default=360, help="Capture height")
    p.add_argument("--effect", default="aged", choices=TransformEngine.EFFECTS)
    p.add_argument("--transition", default="fade", choices=["fade", "snap", "morph"])
    p.add_argument("--gaze-threshold", type=float, default=0.28)
    p.add_argument("--gaze-sustain", type=float, default=0.5, help="Seconds of gaze to activate")
    p.add_argument("--headless", action="store_true", help="No display, save output frames")
    p.add_argument("-n", "--num-frames", type=int, default=10, help="Frames to process in headless mode")
    p.add_argument("--output-dir", default="output", help="Output directory for headless mode")
    p.add_argument("--debug", action="store_true", help="Show debug overlay")
    return p.parse_args()


def run_headless(args):
    """Process N frames and save results. No display needed."""
    os.makedirs(args.output_dir, exist_ok=True)

    print("Initializing pipeline (headless mode)...")
    camera = Camera(args.device, args.width, args.height)
    detector = FaceDetector(min_detection_confidence=0.3, min_tracking_confidence=0.3)
    gaze = GazeDetector(threshold=args.gaze_threshold, sustain_time=0.0)  # No sustain delay for headless
    segmenter = FaceSegmenter()
    transformer = TransformEngine(effect=args.effect)
    compositor = Compositor(camera.width, camera.height, transition="snap")

    print(f"Processing {args.num_frames} frames with effect '{args.effect}'...")

    for i in range(args.num_frames):
        t0 = time.time()
        ret, frame = camera.read()
        if not ret:
            print(f"  Frame {i}: capture failed, skipping")
            continue

        t_cap = time.time()

        # Detect faces
        faces = detector.detect(frame)
        t_det = time.time()

        if not faces:
            # No face: save raw frame
            cv2.imwrite(os.path.join(args.output_dir, f"frame_{i:03d}_noface.jpg"), frame)
            print(f"  Frame {i}: no face detected ({(t_det-t0)*1000:.0f}ms)")
            continue

        face = faces[0]

        # Gaze
        is_active, gaze_ratio = gaze.update(face)
        t_gaze = time.time()

        # Segmentation
        mask = segmenter.segment(frame, face)
        t_seg = time.time()

        # Transform
        transformed = transformer.transform(frame, intensity=1.0, face=face)
        t_tfm = time.time()

        # Composite on black
        output = compositor.composite(transformed, mask, face.bbox, is_active=True)
        t_comp = time.time()

        total = (t_comp - t0) * 1000
        print(f"  Frame {i}: cap={1000*(t_cap-t0):.0f} det={1000*(t_det-t_cap):.0f} "
              f"seg={1000*(t_seg-t_gaze):.0f} tfm={1000*(t_tfm-t_seg):.0f} "
              f"comp={1000*(t_comp-t_tfm):.0f} total={total:.0f}ms "
              f"gaze={gaze_ratio:.3f}")

        # Save both the raw and composited output
        if i == 0:
            cv2.imwrite(os.path.join(args.output_dir, "input_sample.jpg"), frame)
        cv2.imwrite(os.path.join(args.output_dir, f"frame_{i:03d}_{args.effect}.jpg"), output)

        # Also save a side-by-side
        side_by_side = np.hstack([frame, output])
        cv2.imwrite(os.path.join(args.output_dir, f"frame_{i:03d}_compare.jpg"), side_by_side)

    camera.release()
    print(f"\nDone. Output saved to {args.output_dir}/")


def run_live(args):
    """Live display loop with keyboard controls."""
    print("Initializing pipeline (live mode)...")
    camera = Camera(args.device, args.width, args.height)
    detector = FaceDetector(min_detection_confidence=0.3, min_tracking_confidence=0.3)
    gaze = GazeDetector(threshold=args.gaze_threshold, sustain_time=args.gaze_sustain)
    segmenter = FaceSegmenter()
    transformer = TransformEngine(effect=args.effect)
    compositor = Compositor(camera.width, camera.height, transition=args.transition)
    aging = AgingTransform()

    show_debug = args.debug
    aging_mode = False  # Toggle with 'A' key
    transitions = ["fade", "snap", "morph"]
    trans_idx = transitions.index(args.transition)
    fps = 0
    fps_alpha = 0.9
    prev_time = time.time()

    print(f"Effect: {transformer.effect} | Transition: {compositor.transition}")
    print("Controls: E=effect, T=transition, D=debug, A=AI aging, Q=quit")

    window_name = "Magic Mirror"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    while True:
        ret, frame = camera.read()
        if not ret:
            continue

        now = time.time()
        dt = now - prev_time
        if dt > 0:
            fps = fps_alpha * fps + (1 - fps_alpha) * (1.0 / dt)
        prev_time = now

        # Detect
        faces = detector.detect(frame)
        face = faces[0] if faces else None

        # Gaze
        is_active, gaze_ratio = gaze.update(face)

        if face is not None:
            # Segment
            mask = segmenter.segment(frame, face)

            if aging_mode:
                # AI aging mode: submit frames, use result when available
                aging.submit(frame, face, mask)

                ai_result, ai_mask, ai_bbox = aging.get_result()
                if ai_result is not None:
                    # Show the frozen result with its frozen mask — solid, no transition
                    transformed = ai_result
                    mask = ai_mask
                    output = compositor.composite(transformed, mask, face.bbox, is_active=True)
                else:
                    # Not ready yet — show black, don't flash the camera feed
                    output = np.zeros_like(frame)
                effect_label = f"AI:{aging.preset} ({aging.status})"

                # Skip the normal composite below
                if show_debug:
                    display = np.hstack([frame, output])
                    compositor.add_debug_overlay(display, fps, gaze_ratio, is_active, effect_label)
                else:
                    display = output
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('a'):
                    aging_mode = False
                    print("AI aging mode off — back to CV effects")
                elif key == ord('e'):
                    name = aging.cycle_preset()
                    print(f"AI Preset: {name}")
                elif key == ord('d'):
                    show_debug = not show_debug
                continue
            else:
                # Regular effect mode
                intensity = 1.0
                if compositor.transition == "morph":
                    intensity = compositor.get_transition_alpha(is_active)
                transformed = transformer.transform(frame, intensity=intensity, face=face)
                effect_label = transformer.effect

            # Composite
            output = compositor.composite(transformed, mask, face.bbox, is_active)
        else:
            output = np.zeros_like(frame)
            effect_label = f"AI:{aging.preset} ({aging.status})" if aging_mode else transformer.effect

        # Debug overlay
        if show_debug:
            display = np.hstack([frame, output])
            compositor.add_debug_overlay(display, fps, gaze_ratio, is_active, effect_label)
        else:
            display = output

        cv2.imshow(window_name, display)

        # Keyboard
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('a'):
            aging_mode = not aging_mode
            if aging_mode:
                print("AI AGING MODE ON — loading model (first time takes ~10s)...")
                aging.ensure_loaded()
            else:
                print("AI aging mode off — back to CV effects")
        elif key == ord('e'):
            if aging_mode:
                name = aging.cycle_preset()
                print(f"AI Preset: {name}")
            else:
                name = transformer.cycle_effect()
                print(f"Effect: {name}")
        elif key == ord('t'):
            trans_idx = (trans_idx + 1) % len(transitions)
            compositor.transition = transitions[trans_idx]
            compositor._transition_start = None
            compositor._morph_start = None
            print(f"Transition: {transitions[trans_idx]}")
        elif key == ord('d'):
            show_debug = not show_debug

    camera.release()
    cv2.destroyAllWindows()


def main():
    args = parse_args()
    if args.headless:
        run_headless(args)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
