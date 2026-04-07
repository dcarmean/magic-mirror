# Magic Mirror - Project Plan

A real-time face transformation mirror that uses a two-way acrylic mirror over an LCD display to overlay AI-generated face transformations onto a viewer's reflection.

---

## Prototyping vs Production

> **This plan is structured for prototyping on a desktop/laptop without a discrete GPU.**
> The prototype validates the full software pipeline using a webcam and monitor — no physical mirror build required yet.
>
> **Future: Jetson AGX Thor deployment.** Once the pipeline is proven, the code will be ported to NVIDIA Jetson AGX Thor (T5000/T4000) with CUDA + TensorRT. The key migration steps are:
> - Replace `openvino` with `tensorrt` for inference acceleration
> - Replace `onnxruntime` (CPU/iGPU) with `onnxruntime-gpu` (CUDA)
> - Re-export all models from OpenVINO IR format to TensorRT engines
> - Swap OpenCV camera backend if needed for Jetson CSI cameras
> - Expected performance jump: **1-3 FPS (prototype) -> 7-15 FPS (Jetson Thor)**
>
> The pipeline architecture, state machine, calibration, and compositing code will transfer directly — only the inference backend changes.

---

## Prototype Hardware

| Component | Specification |
|---|---|
| Machine | "Box" — desktop/laptop |
| CPU | Intel i7-1260P (4P + 8E cores, 2.1 GHz) |
| iGPU | Intel Iris Xe (96 EUs) |
| Discrete GPU | **None** |
| RAM | 64 GB |
| OS | Windows 11 / WSL2 (Linux 6.6) |
| Camera | USB webcam (built-in or external) |
| Display | Monitor (standard — no mirror for prototype) |

---

## Prototype Latency Budget

| Pipeline Stage | Estimated Time | Cumulative |
|---|---|---|
| Camera capture | ~1 ms | 1 ms |
| Face detection + landmarks (CPU) | ~15-20 ms | 20 ms |
| Gaze detection | ~0 ms | 20 ms |
| Face segmentation (CPU) | ~15-20 ms | 40 ms |
| Face transformation (OpenVINO/iGPU) | ~300-700 ms | 400-740 ms |
| Composite + transition | ~1 ms | 401-741 ms |
| Display refresh | ~16 ms | 417-757 ms |

**Expected prototype throughput: ~1-3 FPS** (adequate for pipeline validation; transition animations mask the low rate)

| Transformation Approach | Expected FPS | Notes |
|---|---|---|
| Neural style transfer | 5-10 FPS | Lightweight, good for initial testing |
| GAN-based aging (SAM/FRAN) | 2-5 FPS | Smaller models, CPU-viable |
| LCM + OpenVINO on iGPU | 1-3 FPS | Best quality/speed balance for prototype |
| StreamDiffusion (CPU-only) | 0.2-0.5 FPS | Too slow — skip for prototyping |

---

## Project Stages

### Stage 1: Prototype Environment Setup -- DONE

- [x] Set up Python environment on WSL2 (system Python 3.10)
- [x] Install all Python package dependencies (mediapipe 0.10.21, opencv-python, numpy, Pillow)
- [x] Verify USB webcam capture via OpenCV (640x360 MJPG over usbipd bridge)
- [x] Verify display output via WSLg (cv2.imshow with WINDOW_NORMAL)
- [x] Download MediaPipe model files (face_landmarker, selfie_segmenter)
- [ ] Install OpenVINO toolkit (deferred — CPU effects fast enough for initial prototype)

### Stage 2: Camera Capture & Face Detection Pipeline -- DONE

- [x] Implement camera capture module (USB webcam, MJPG codec, usbipd-compatible)
- [x] Integrate MediaPipe Face Mesh for 478 landmark detection (468 + 10 iris)
- [x] Extract face bounding box, eye/nose/mouth/jawline geometry
- [x] Extract iris positions for gaze detection
- [x] Benchmarked: ~5ms detection at 640x360 on i7-1260P

### Stage 3: Gaze Detection & Activation Gate -- DONE

- [x] Implement gaze direction computation from iris + eye corner landmarks
- [x] Define "looking at camera" threshold (configurable, default 0.28)
- [x] Add configurable sustained-gaze trigger (default 0.5s hold to activate)
- [x] Implement activation state machine: idle -> detected -> active -> cooldown
- [ ] Test false-activation rate and tune thresholds

### Stage 4: Face Segmentation & Alignment -- DONE

- [x] Integrate MediaPipe Selfie Segmentation (CPU)
- [x] Implement face pixel isolation using segmentation mask + face oval landmarks
- [x] For prototype: camera and display are separate, alignment = identity transform
- [ ] Stub out the homography calibration interface (will be used on physical mirror)

### Stage 5: Face Transformation Engine (Prototype) -- DONE (CPU effects)

- [x] Implement 6 CPU-based effects: aged, ghost, sketch, stylize, emboss, negative
- [x] Swappable backend architecture (TransformEngine class with pluggable effects)
- [x] Effect cycling via keyboard (E key)
- [x] Intensity parameter for progressive morph transitions
- [ ] Set up LCM pipeline via `optimum-intel` + OpenVINO on Iris Xe iGPU
- [ ] Export LCM / diffusion models to OpenVINO IR format
- [ ] Add ML-based aging, de-aging, stylization presets

### Stage 6: Compositing, Transitions & Display -- DONE

- [x] Composite transformed face onto pure black canvas
- [x] Implement edge feathering (Gaussian blur alpha blending along mask boundary)
- [x] Build transition modes:
  - [x] Gradual fade (1.5s dreamlike reveal)
  - [x] Instant snap (startling effect)
  - [x] Progressive morph (intensifies over 5s of sustained gaze)
- [x] Display output via WSLg (cv2.imshow, resizable window)
- [x] Side-by-side debug view (camera feed + mirror output, toggle with D key)

### Stage 7: Integration & Pipeline Validation -- IN PROGRESS

- [x] End-to-end pipeline integration (all stages running together)
- [x] Measured actual latency: 15-147ms per frame depending on effect (640x360)
- [ ] Test with multiple faces in frame
- [ ] Validate state machine transitions under varied conditions
- [ ] Record demo video of working prototype
- [ ] Document any pipeline bottlenecks for Jetson optimization

### Stage 8 (Future): Physical Mirror Build & Jetson Deployment

> This stage happens after prototype validation. Kept here for planning.

- [ ] Order hardware: Jetson AGX Thor dev kit, LCD panel, two-way acrylic, enclosure
- [ ] Assemble physical mirror unit with ventilation
- [ ] Flash JetPack 7.1, install CUDA + TensorRT
- [ ] Port inference backend: OpenVINO -> TensorRT
- [ ] Re-export all models to TensorRT engine format
- [ ] Run camera-to-display homography calibration (OpenCV checkerboard)
- [ ] Brightness calibration of LCD through two-way mirror
- [ ] End-to-end optimization targeting <150ms / 7-15 FPS
- [ ] Multi-person support (2-3 concurrent faces)
- [ ] Thermal stress testing (130W in enclosed cabinet)
- [ ] Privacy audit: no storage, no network, signage, physical camera switch
- [ ] Stability testing for unattended public deployment

---

## Package Dependencies

### Prototype (Intel / No Discrete GPU)

#### System
| Package | Purpose |
|---|---|
| OpenVINO Toolkit | Intel-optimized inference (replaces CUDA/TensorRT) |
| Python 3.10+ | Runtime |

#### Python Packages
| Package | Purpose |
|---|---|
| `opencv-python` | Camera capture, image processing, display |
| `mediapipe` | Face Mesh (landmarks), Selfie Segmentation |
| `numpy` | Array/matrix operations |
| `openvino` | Intel inference runtime (iGPU + CPU) |
| `optimum-intel` | Hugging Face models -> OpenVINO integration |
| `torch` (PyTorch, CPU) | Model loading, neural style transfer |
| `torchvision` | Image transforms, pretrained model utilities |
| `diffusers` | Hugging Face diffusion pipeline (LCM) |
| `transformers` | Model hub, tokenizers |
| `accelerate` | Model loading/optimization |
| `onnxruntime` | ONNX model inference (CPU fallback) |
| `insightface` | Face analysis (used by InstantID) |
| `Pillow` | Image I/O and manipulation |
| `scipy` | Spatial transforms, signal processing |
| `pygame` | Fullscreen display output (alternative to OpenCV highgui) |

#### AI Models (downloaded at setup)
| Model | Source | Format |
|---|---|---|
| MediaPipe Face Mesh | Google MediaPipe model zoo | TFLite (built-in) |
| MediaPipe Selfie Segmentation | Google MediaPipe model zoo | TFLite (built-in) |
| LCM (Latent Consistency Model) | Hugging Face Hub | OpenVINO IR |
| Neural style transfer models | PyTorch model zoo | PyTorch / ONNX |
| InstantID (optional) | github.com/InstantID/InstantID | OpenVINO IR |

### Production (Jetson Thor — Future)

| Swap | From (prototype) | To (production) |
|---|---|---|
| Inference runtime | `openvino` | `tensorrt`, CUDA, cuDNN |
| ONNX runtime | `onnxruntime` (CPU) | `onnxruntime-gpu` (CUDA) |
| Model format | OpenVINO IR | TensorRT engines |
| Diffusion pipeline | `optimum-intel` | `streamdiffusion` (native CUDA) |
| Platform SDK | — | JetPack 7.1 |

---

## Hardware Bill of Materials

### Prototype (Current)
| Component | Status | Cost |
|---|---|---|
| "Box" (i7-1260P, 64GB RAM) | Already have | $0 |
| USB Webcam | Need (or use built-in) | $0-80 |
| **Total** | | **$0-80** |

### Production (Future)
| Component | Specification | Est. Cost |
|---|---|---|
| NVIDIA Jetson AGX Thor Dev Kit | T5000, 128 GB, 2,070 FP4 TFLOPS | $3,499 |
| LCD Panel | 24"+ diagonal, stripped of housing | $150-300 |
| Two-Way Mirrored Acrylic | 1/8" thick, sized to display | $30-60 |
| USB Webcam | 1080p, 30 FPS, decent low-light | $30-80 |
| Frame / Enclosure | Medicine cabinet or custom build | $50-200 |
| Cables (HDMI, USB 3.2) | Thor to display, camera to Thor | $20-35 |
| Ventilation / Cooling | Fans, ducting, vent slots | $20-50 |
| Privacy Signage + Camera Switch | Physical toggle switch, printed sign | $10-20 |
| **Total** | | **~$3,800-4,250** |

> **Production note:** Jetson T4000 module ($1,999) with 1,200 FP4 TFLOPS and 64 GB RAM can replace the T5000 for deployment, reducing total cost by ~$1,500.

---

## Physical Setup

### Prototype
```
  ┌──────────────┐
  │  USB Webcam   │
  │      ○        │
  └──────┬───────┘
         │ USB
  ┌──────┴───────┐         ┌──────────────┐
  │   "Box"      │  HDMI   │   Monitor    │
  │  i7-1260P    │────────>│  (simulates  │
  │  64 GB RAM   │         │   mirror)    │
  └──────────────┘         └──────────────┘
```

### Production (Future)
```
┌─────────────────────────────┐
│        Frame / Cabinet      │
│  ┌───────────────────────┐  │
│  │   USB Camera (top)    │  │
│  │   ○                   │  │
│  │                       │  │
│  │  Two-Way Mirror       │  │
│  │  (acrylic, front)     │  │
│  │                       │  │
│  │  LCD Panel            │  │
│  │  (behind mirror)      │  │
│  │                       │  │
│  └───────────────────────┘  │
│                             │
│  ┌───────────────────────┐  │
│  │ Jetson AGX Thor       │  │
│  │ (behind/below panel)  │  │
│  └───────────────────────┘  │
│  ═══ Vent Slots ═══        │
└─────────────────────────────┘
```

---

## Key Design Decisions

- **Prototype-first:** Validate full pipeline on available hardware before investing in Jetson
- **OpenVINO for Intel:** Leverage Iris Xe iGPU instead of CPU-only inference
- **Swappable inference backend:** Architecture allows drop-in replacement of OpenVINO with TensorRT
- **Activation:** Gaze-triggered (viewer must look directly into camera/mirror)
- **Privacy-first:** All processing local, no storage, no network, physical camera switch
- **Transformation approach:** LCM + OpenVINO (prototype) -> StreamDiffusion + TensorRT (production)
- **Transition style:** Configurable per installation (fade / snap / progressive morph)
- **Multi-person:** Supported at reduced FPS (prototype: 1 face; production: 2-3 concurrent)

---

## TODO Summary

### Prototype Phase (Current — on "Box")
- [x] Set up Python environment and install dependencies
- [x] Verify webcam capture (640x360 MJPG via usbipd)
- [x] Verify display output (WSLg / cv2.imshow)
- [x] Download MediaPipe model files
- [x] Build and test camera capture module
- [x] Implement face detection + landmark pipeline (MediaPipe, CPU, ~5ms)
- [x] Implement gaze detection activation gate
- [x] Implement face segmentation (MediaPipe Selfie Segmentation)
- [x] Implement 6 CPU-based transform effects
- [x] Build compositing layer with edge feathering on black canvas
- [x] Implement transition animations (fade, snap, morph)
- [x] End-to-end integration and latency measurement (15-147ms)
- [ ] Tune gaze detection thresholds and false-activation rate
- [ ] Stub out calibration interface for physical mirror
- [ ] Integrate LCM diffusion via OpenVINO on Iris Xe iGPU
- [ ] Multi-face support testing
- [ ] Record demo video of working prototype

### Production Phase (Future — on Jetson AGX Thor)
- [ ] Order hardware components (Jetson Thor dev kit, LCD, acrylic, camera, enclosure)
- [ ] Assemble physical mirror unit with ventilation
- [ ] Flash JetPack 7.1 and configure environment
- [ ] Port inference: OpenVINO -> TensorRT, re-export all models
- [ ] Run camera-to-display homography calibration
- [ ] End-to-end optimization (<150ms target, 7-15 FPS)
- [ ] Multi-person support (2-3 concurrent faces)
- [ ] Thermal, lighting, and stability testing
- [ ] Privacy audit (no storage, no network, signage, camera switch)
- [ ] Deploy for unattended public use
