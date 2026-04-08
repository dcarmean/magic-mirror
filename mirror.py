#!/usr/bin/env python3
"""Magic Mirror - Fullscreen Mirror Display

Pure mirror output: transformed face on black, fullscreen at native resolution.
No debug overlay, no side-by-side. Just the mirror.

Usage:
    python3 mirror.py                    # Default: aged effect, fade transition
    python3 mirror.py --effect demon     # Start with a specific effect
    python3 mirror.py --ai               # Start in AI aging mode

Controls:
    E - Cycle effects (or AI presets in AI mode)
    T - Cycle transitions (fade / snap / morph)
    A - Toggle AI aging mode
    F - Toggle fullscreen
    Q / ESC - Quit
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


DISPLAY_W = 1080
DISPLAY_H = 1920


def parse_args():
    p = argparse.ArgumentParser(description="Magic Mirror - Fullscreen Display")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--width", type=int, default=640, help="Capture width")
    p.add_argument("--height", type=int, default=360, help="Capture height")
    p.add_argument("--effect", default="aged", choices=TransformEngine.EFFECTS)
    p.add_argument("--transition", default="fade", choices=["fade", "snap", "morph"])
    p.add_argument("--gaze-threshold", type=float, default=0.28)
    p.add_argument("--gaze-sustain", type=float, default=0.5)
    p.add_argument("--ai", action="store_true", help="Start in AI aging mode")
    return p.parse_args()


def face_to_display(frame, mask, face, display_w, display_h, x_offset=0, y_offset=0, scale_factor=1.0, v_stretch=1.0):
    """Crop around the face, scale it large, and position on the display."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = face.bbox
    face_w = x2 - x1
    face_h = y2 - y1

    # Expand crop around face — generous padding for head/hair/neck
    pad_x = int(face_w * 0.6)
    pad_y_top = int(face_h * 2.0)   # very generous room above for full head/hair/crown
    pad_y_bot = int(face_h * 0.4)
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y_top)
    cx2 = min(fw, x2 + pad_x)
    cy2 = min(fh, y2 + pad_y_bot)

    crop = frame[cy1:cy2, cx1:cx2]
    crop_mask = mask[cy1:cy2, cx1:cx2]

    # Scale crop to fill display width, then apply user scale factor
    crop_h, crop_w = crop.shape[:2]
    base_scale = display_w / crop_w
    total_scale = base_scale * scale_factor
    new_w = int(crop_w * total_scale)
    new_h = int(crop_h * total_scale * v_stretch)  # apply vertical stretch

    crop_scaled = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    mask_scaled = cv2.resize(crop_mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Position: default to upper area, then apply user offsets
    canvas = np.zeros((display_h, display_w, 3), dtype=np.uint8)
    mask_canvas = np.zeros((display_h, display_w), dtype=np.float32)

    x_off = (display_w - new_w) // 2 + x_offset
    y_off = display_h // 10 + y_offset  # default ~1/10 from top

    # Compute valid src/dst regions (handle clipping)
    src_x1 = max(0, -x_off)
    src_y1 = max(0, -y_off)
    dst_x1 = max(0, x_off)
    dst_y1 = max(0, y_off)
    copy_w = min(new_w - src_x1, display_w - dst_x1)
    copy_h = min(new_h - src_y1, display_h - dst_y1)

    if copy_w > 0 and copy_h > 0:
        canvas[dst_y1:dst_y1+copy_h, dst_x1:dst_x1+copy_w] = crop_scaled[src_y1:src_y1+copy_h, src_x1:src_x1+copy_w]
        mask_canvas[dst_y1:dst_y1+copy_h, dst_x1:dst_x1+copy_w] = mask_scaled[src_y1:src_y1+copy_h, src_x1:src_x1+copy_w]

    return canvas, mask_canvas


def main():
    args = parse_args()

    print("Initializing Magic Mirror (fullscreen)...")
    camera = Camera(args.device, args.width, args.height)
    detector = FaceDetector(min_detection_confidence=0.3, min_tracking_confidence=0.3)
    gaze = GazeDetector(threshold=args.gaze_threshold, sustain_time=args.gaze_sustain)
    segmenter = FaceSegmenter()
    transformer = TransformEngine(effect=args.effect)
    compositor = Compositor(DISPLAY_W, DISPLAY_H, transition=args.transition)
    aging = AgingTransform()

    aging_mode = args.ai
    if aging_mode:
        print("AI aging mode — loading model...")
        aging.ensure_loaded()

    transitions = ["fade", "snap", "morph"]
    trans_idx = transitions.index(args.transition)
    effect_on = True  # spacebar toggles display on/off

    # Position/scale adjustments (arrow keys and +/-)
    adj_x = 20
    adj_y = -340
    adj_scale = 1.00
    adj_vstretch = 1.04
    STEP_PX = 20
    STEP_SCALE = 0.05

    # Head tracking state
    ref_face_center = None  # reference position (set on first detection)
    track_x = 0
    track_y = 0
    smooth_bbox = None  # smoothed bounding box for stable cropping
    TRACK_SCALE = 3.0  # amplify head movement for display (camera px -> display px)
    TRACK_SMOOTH = 0.3  # tracking smoothing (lower = more responsive)
    BBOX_SMOOTH = 0.5   # bbox smoothing (higher = more stable crop)

    # Camera angle note: proper correction needs homography calibration
    # (checkerboard step from concept doc). For now, use arrow keys to offset.
    cam_angle = 0

    # Segmentation: smooth transitions instead of hard swaps
    cached_mask = None
    seg_frame_count = 0
    SEG_INTERVAL = 3  # only run segmentation every N frames
    MASK_SMOOTH = 0.6  # blend old mask with new (higher = smoother, more lag)

    # Fullscreen window
    window_name = "Magic Mirror"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    black = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)

    print(f"Display: {DISPLAY_W}x{DISPLAY_H} (portrait)")
    print(f"Effect: {transformer.effect} | Transition: {compositor.transition}")
    print("Controls: E=effect, T=transition, A=AI aging, F=fullscreen, arrows=position, +/-=scale, Q/ESC=quit")

    # Show black immediately so the window appears
    cv2.imshow(window_name, black)
    cv2.waitKey(1)

    while True:
        ret, frame = camera.read()
        if not ret:
            cv2.imshow(window_name, black)
            if cv2.waitKey(30) & 0xFF in (ord('q'), 27):
                break
            continue

        # Mirror flip — so the image behaves like a real mirror
        frame = cv2.flip(frame, 1)

        # Detect
        faces = detector.detect(frame)
        face = faces[0] if faces else None

        # Gaze (bypassed for prototype — always active when face detected)
        _, gaze_ratio = gaze.update(face)
        is_active = face is not None

        if face is not None:
            # Smooth the bounding box to prevent crop jitter
            raw_bbox = np.array(face.bbox, dtype=np.float64)
            if smooth_bbox is None:
                smooth_bbox = raw_bbox.copy()
            else:
                smooth_bbox = smooth_bbox * BBOX_SMOOTH + raw_bbox * (1 - BBOX_SMOOTH)
            # Apply smoothed bbox back to face for stable cropping
            face.bbox = tuple(smooth_bbox.astype(int))

            # Head tracking: compute offset from reference position
            face_center = np.array([(face.bbox[0] + face.bbox[2]) / 2,
                                     (face.bbox[1] + face.bbox[3]) / 2])
            if ref_face_center is None:
                ref_face_center = face_center.copy()

            delta = face_center - ref_face_center
            target_x = delta[0] * TRACK_SCALE
            target_y = delta[1] * TRACK_SCALE
            track_x = track_x * TRACK_SMOOTH + target_x * (1 - TRACK_SMOOTH)
            track_y = track_y * TRACK_SMOOTH + target_y * (1 - TRACK_SMOOTH)

            angle_offset_y = 0

            # Segmentation: run periodically, blend smoothly to avoid popping
            seg_frame_count += 1
            if seg_frame_count >= SEG_INTERVAL or cached_mask is None:
                new_mask = segmenter.segment(frame, face)
                if cached_mask is None:
                    cached_mask = new_mask
                else:
                    # Smooth blend: gradually transition to new mask
                    cached_mask = cached_mask * MASK_SMOOTH + new_mask * (1 - MASK_SMOOTH)
                seg_frame_count = 0
            mask = cached_mask

            if aging_mode:
                aging.submit(frame, face, mask)
                ai_result, ai_mask, ai_bbox = aging.get_result()
                if ai_result is not None:
                    transformed = ai_result
                    mask = ai_mask
                    # Scale and composite
                    t_scaled, m_scaled = face_to_display(transformed, mask, face, DISPLAY_W, DISPLAY_H,
                                                             adj_x + int(track_x), adj_y + int(track_y) + angle_offset_y, adj_scale, adj_vstretch)
                    m_feathered = cv2.GaussianBlur(m_scaled, (21, 21), 0)
                    mask_3ch = np.stack([m_feathered] * 3, axis=-1)
                    output = (t_scaled.astype(np.float32) * mask_3ch).astype(np.uint8)
                else:
                    output = black
            else:
                # Regular CV effect
                intensity = 1.0
                if compositor.transition == "morph":
                    intensity = compositor.get_transition_alpha(is_active)
                transformed = transformer.transform(frame, intensity=intensity, face=face)

                # Scale to display
                t_scaled, m_scaled = face_to_display(transformed, mask, face, DISPLAY_W, DISPLAY_H,
                                                             adj_x + int(track_x), adj_y + int(track_y) + angle_offset_y, adj_scale, adj_vstretch)

                # Apply transition alpha
                alpha = compositor.get_transition_alpha(is_active)
                if alpha <= 0:
                    output = black
                else:
                    m_final = m_scaled * alpha
                    m_feathered = cv2.GaussianBlur(m_final, (21, 21), 0)
                    mask_3ch = np.stack([m_feathered] * 3, axis=-1)
                    output = (t_scaled.astype(np.float32) * mask_3ch).astype(np.uint8)
        else:
            output = black
            # Reset tracking when face is lost
            ref_face_center = None
            smooth_bbox = None
            track_x = 0
            track_y = 0

        if not effect_on:
            output = black

        cv2.imshow(window_name, output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # Q or ESC
            break
        elif key == ord(' '):  # Spacebar: toggle effect on/off
            effect_on = not effect_on
            print(f"Effect {'ON' if effect_on else 'OFF'}")
        elif key == ord('a'):
            aging_mode = not aging_mode
            if aging_mode:
                print("AI aging mode ON")
                aging.ensure_loaded()
            else:
                print("AI aging mode off")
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
        elif key == ord('f'):
            prop = cv2.getWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN)
            if prop == cv2.WINDOW_FULLSCREEN:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            else:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        # Arrow keys (OpenCV returns special keys as 0-3 on some platforms)
        elif key == 82 or key == 0:  # Up arrow
            adj_y -= STEP_PX
            print(f"Position: x={adj_x} y={adj_y} scale={adj_scale:.2f}")
        elif key == 84 or key == 1:  # Down arrow
            adj_y += STEP_PX
            print(f"Position: x={adj_x} y={adj_y} scale={adj_scale:.2f}")
        elif key == 81 or key == 2:  # Left arrow
            adj_x -= STEP_PX
            print(f"Position: x={adj_x} y={adj_y} scale={adj_scale:.2f}")
        elif key == 83 or key == 3:  # Right arrow
            adj_x += STEP_PX
            print(f"Position: x={adj_x} y={adj_y} scale={adj_scale:.2f}")
        elif key == ord('+') or key == ord('='):  # + (bigger)
            adj_scale += STEP_SCALE
            print(f"Position: x={adj_x} y={adj_y} scale={adj_scale:.2f}")
        elif key == ord('-') or key == ord('_'):  # - (smaller)
            adj_scale = max(0.3, adj_scale - STEP_SCALE)
            print(f"Position: x={adj_x} y={adj_y} scale={adj_scale:.2f}")
        elif key == ord('r'):  # Reset tracking reference to current head position
            ref_face_center = None
            smooth_bbox = None
            track_x = 0
            track_y = 0
            print("Tracking reference reset")
        elif key == ord('['):  # Decrease vertical stretch
            adj_vstretch = max(0.7, adj_vstretch - 0.02)
            print(f"V-stretch: {adj_vstretch:.2f}")
        elif key == ord(']'):  # Increase vertical stretch
            adj_vstretch += 0.02
            print(f"V-stretch: {adj_vstretch:.2f}")
        elif key == ord('p'):  # Print current settings for baking in defaults
            print(f"Current settings: adj_x={adj_x} adj_y={adj_y} adj_scale={adj_scale:.2f} v_stretch={adj_vstretch:.2f}")

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
