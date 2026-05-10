# Magic Mirror

Real-time face transformation displayed through a two-way acrylic mirror. A camera captures the viewer's face, applies visual effects (CV filters or AI diffusion), and composites the result onto a black background behind the mirror -- so the viewer sees their transformed reflection floating in the glass.

## Quick Start

```bash
# Install dependencies (CPU-only; AI aging mode pulls ~5GB of models on first run)
pip install -r requirements.txt

# Attach USB camera to WSL (from Windows admin PowerShell):
#   usbipd list
#   usbipd bind --busid <BUSID>
#   usbipd attach --wsl --busid <BUSID>

# Run the mirror (fullscreen, production mode)
python3 mirror.py 2>/dev/null

# Run the debug UI (side-by-side camera + output)
python3 main.py --debug 2>/dev/null
```

The `2>/dev/null` suppresses harmless JPEG warnings from the usbipd USB-over-IP bridge.

## Entry Points

| File | Purpose |
|------|---------|
| `mirror.py` | **Production.** Fullscreen black canvas, calibrated for the physical mirror. |
| `main.py` | **Debug/dev.** Windowed, side-by-side view, headless batch mode. |
| `aging_test.py` | **Standalone.** Runs AI aging presets on a single image to evaluate quality. |

## Architecture

```
Camera --> FaceDetector --> GazeDetector --> FaceSegmenter --> TransformEngine --> Compositor --> Display
(capture.py) (detector.py)   (gaze.py)    (segmentation.py)  (transform.py)   (compositor.py)
                                                              (aging.py for AI mode)
```

All modules are in `src/`. The pipeline runs per-frame:

1. **Capture** -- USB webcam via OpenCV, MJPG codec (required for usbipd bridge). Frame is flipped horizontally so it behaves like a real mirror.
2. **Detection** -- MediaPipe Face Mesh (478 landmarks including iris). Returns `FaceResult` with bounding box, eye corners, iris positions.
3. **Gaze** -- Computes iris-to-eye-corner ratio to detect direct gaze. Currently bypassed in `mirror.py` (effect is always on when a face is detected), but the module is wired up and can be re-enabled.
4. **Segmentation** -- MediaPipe Selfie Segmentation + face oval landmarks with directional dilation (upward only) to capture the full head/hair without grabbing the shirt. Runs every 3rd frame and blends smoothly to avoid popping.
5. **Transform** -- 12 real-time CV effects (~15fps) or 5 AI diffusion presets (~20s/frame on CPU). See below.
6. **Compositing** -- Masked face on black canvas with feathered edges. Supports fade, snap, and morph transitions.

### Head Tracking & Calibration (mirror.py only)

The bounding box is smoothed to prevent crop jitter. Head position is tracked relative to a reference point and amplified to display coordinates, so the face image follows the viewer's movement. Calibration values (position offset, scale, vertical stretch) are baked in but adjustable at runtime via keyboard.

## Effects

### CV Effects (real-time)
`aged`, `ghost`, `sketch`, `stylize`, `emboss`, `negative`, `demon`, `skull`, `glitch`, `melt`, `void`, `xray`

The first 6 are filter-based. The last 6 are landmark-driven (they use face geometry to place eyes, fangs, cracks, etc.).

### AI Diffusion Presets (~20s/frame, CPU)
`aged_light`, `aged_medium`, `aged_heavy`, `young`, `zombie_ai`

Uses Stable Diffusion 1.5 + LCM-LoRA (4-step inference). Runs in a background thread so the UI stays responsive. Requires a GPU for real-time use.

## Controls (mirror.py)

| Key | Action |
|-----|--------|
| Space | Toggle effect on/off |
| E | Cycle effects (or AI presets in AI mode) |
| T | Cycle transitions: fade / snap / morph |
| A | Toggle AI aging mode |
| Arrows | Adjust position |
| +/- | Adjust scale |
| [ ] | Adjust vertical stretch |
| P | Print current calibration values |
| R | Reset head tracking reference |
| F | Toggle fullscreen |
| Q/ESC | Quit |

## Hardware

**Current prototype:**
- Intel i7-1260P, 64GB RAM, Intel Iris Xe iGPU (no discrete GPU)
- Windows 11 / WSL2 (Ubuntu)
- USB webcam attached via usbipd-win
- 1080x1920 portrait monitor behind two-way acrylic mirror
- Camera mounted at top of mirror frame

**Key constraints:**
- `mediapipe` pinned to <0.10.33 (newer versions require libGLESv2)
- `numpy` pinned to <2 for mediapipe compatibility
- Camera uses MJPG codec (required for usbipd USB-over-IP bridge)
- Room needs some ambient light for face detection to work

## Project Files

```
mirror.py              # Production fullscreen display
main.py                # Debug mode with side-by-side view
aging_test.py          # Standalone AI aging quality test
requirements.txt       # Python dependencies
src/
  capture.py           # Camera wrapper (MJPG, usbipd-compatible)
  detector.py          # Face detection + 478 landmarks (MediaPipe Face Mesh)
  gaze.py              # Gaze direction from iris position
  segmentation.py      # Face pixel isolation (selfie seg + directional dilation)
  transform.py         # 12 CV effects (6 filter + 6 landmark-driven)
  aging.py             # AI diffusion aging (background thread)
  compositor.py        # Black canvas compositing + transitions + debug overlay
models/                # MediaPipe model files (auto-downloaded)
PLAN.md                # Original project plan with future Jetson deployment notes
STARTUP.md             # Step-by-step cold start instructions
```

## Known Limitations / Next Steps

- **No GPU** -- AI aging is ~20s/frame on CPU. An RTX 3060 (~$200) would bring it to ~3-5fps.
- **Single face only** -- pipeline processes faces[0] and ignores the rest.
- **No homography calibration** -- camera angle correction is done manually via arrow keys and vertical stretch. A proper checkerboard calibration would fix perspective foreshortening.
- **Gaze gate bypassed** -- the gaze detection module works but is disabled in mirror mode. Re-enable in `mirror.py` by changing `is_active = face is not None` to use the gaze result.
- **Manual camera attach** -- requires `usbipd attach` from Windows each boot. Could be automated with a startup script.
