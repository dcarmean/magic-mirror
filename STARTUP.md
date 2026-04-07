# Magic Mirror - Startup Guide

Step-by-step instructions to get the prototype running after a cold restart.

---

## 1. Open WSL Terminal

Open Windows Terminal or PowerShell, then:
```
wsl
```

## 2. Attach the USB Webcam to WSL

In a **separate Windows admin PowerShell** (not WSL):

```powershell
# List USB devices to find the webcam
usbipd list

# Bind and attach (use the BUSID shown for the webcam, was 2-1 last time)
usbipd bind --busid 2-1
usbipd attach --wsl --busid 2-1
```

> **Note:** The BUSID may change if you plug the webcam into a different USB port. Check `usbipd list` each time.

## 3. Verify the Webcam in WSL

Back in the WSL terminal:
```bash
ls /dev/video*
```
You should see `/dev/video0` and `/dev/video1`. If not, re-run the `usbipd attach` command.

## 4. Navigate to the Project

```bash
cd ~/magic_mirror
```

## 5. Run the Magic Mirror

### Live mode (with display window):
```bash
python3 main.py --debug 2>/dev/null
```

### Live mode with a specific starting effect:
```bash
python3 main.py --debug --effect demon 2>/dev/null
```

### Headless mode (save output frames, no display):
```bash
python3 main.py --headless -n 10 --effect skull
```

> The `2>/dev/null` suppresses harmless "Corrupt JPEG" warnings from the usbipd USB-over-IP bridge.

## 6. Controls (Live Mode)

| Key | Action |
|-----|--------|
| **E** | Cycle to next effect |
| **T** | Cycle transition mode (fade / snap / morph) |
| **D** | Toggle debug overlay (side-by-side view) |
| **Q** | Quit |

## 7. Available Effects

| # | Effect | Description |
|---|--------|-------------|
| 1 | `aged` | Sepia tint, contrast boost, skin texture |
| 2 | `ghost` | Pale blue, high contrast, ethereal |
| 3 | `sketch` | Pencil sketch |
| 4 | `stylize` | Oil painting |
| 5 | `emboss` | Stone relief |
| 6 | `negative` | Inverted colors, hue shift |
| 7 | `demon` | Crimson skin, glowing eyes, fangs with blood |
| 8 | `skull` | Bone-white, black eye sockets, grinning teeth |
| 9 | `glitch` | RGB channel tear, scanlines, face fragmentation |
| 10 | `melt` | Face drips downward, accumulates over time |
| 11 | `void` | Black hole eyes, ink tendrils, screaming mouth |
| 12 | `xray` | Blue medical imaging with skeletal wireframe |

## 8. Command-Line Options

```
--device N        Camera device index (default: 0)
--width N         Capture width (default: 640)
--height N        Capture height (default: 360)
--effect NAME     Starting effect
--transition MODE fade, snap, or morph (default: fade)
--gaze-threshold  Iris offset ratio for "looking at camera" (default: 0.28)
--gaze-sustain N  Seconds of sustained gaze to activate (default: 0.5)
--debug           Show debug overlay with FPS, gaze ratio, state
--headless        No display, save frames to output/
-n N              Number of frames in headless mode (default: 10)
```

## Troubleshooting

### "Failed to open camera 0"
The webcam isn't attached to WSL. Re-run `usbipd attach --wsl --busid 2-1` from Windows admin PowerShell.

### No face detected
- Make sure you're facing the camera and reasonably well-lit
- The camera needs a somewhat frontal view for MediaPipe Face Mesh to work
- Side profiles may not be detected

### Window too small
The window opens at 1280x720. It should be resizable by dragging the edges.

### Camera BUSID changed
If you plugged the webcam into a different USB port, run `usbipd list` to find the new BUSID.
