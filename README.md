# 👁️ Eye Controlled Virtual Mouse

Control your computer mouse cursor using **only your eye movement** through a webcam.  
No external hardware required — just your laptop camera.

---

## 📁 Project Structure

```
eye_controlled_mouse/
│
├── main.py                        ← Entry point — run this file
│
├── config/
│   ├── __init__.py
│   └── settings.py                ← All tunable parameters (camera, smoothing, calibration)
│
├── core/
│   ├── __init__.py
│   ├── face_detector.py           ← MediaPipe FaceMesh wrapper + landmark extraction
│   ├── iris_tracker.py            ← Gaze ratio computation from iris position
│   ├── smoother.py                ← EMA + Kalman filter smoothing pipeline
│   ├── mouse_controller.py        ← PyAutoGUI mouse movement + clicks
│   └── blink_detector.py          ← Eye Aspect Ratio blink detection
│
├── calibration/
│   ├── __init__.py
│   ├── calibration.py             ← 5-point affine calibration system
│   └── calibration_data.npy       ← Auto-generated after first calibration
│
├── utils/
│   ├── __init__.py
│   ├── fps_counter.py             ← Rolling-window FPS meter
│   ├── debug_overlay.py           ← HUD drawn on camera preview
│   └── logger.py                  ← Console + file logging
│
├── logs/                          ← Auto-generated log files
├── .vscode/
│   ├── launch.json                ← VS Code Run / Debug configs
│   └── settings.json              ← Python interpreter & formatting
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### Step 1 — Prerequisites

Make sure you have **Python 3.10 or 3.11** installed.  
Check your version:

```bash
python --version
```

> ⚠️ Python 3.12+ may have MediaPipe compatibility issues. Use 3.10 or 3.11.

---

### Step 2 — Open the project in VS Code

```bash
# Navigate into the project folder
cd eye_controlled_mouse

# Open in VS Code
code .
```

---

### Step 3 — Create a virtual environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` at the start of your terminal prompt.

---

### Step 4 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Full command (if you want to install packages individually):

```bash
pip install opencv-python==4.9.0.80
pip install mediapipe==0.10.14
pip install pyautogui==0.9.54
pip install numpy==1.26.4
pip install scipy==1.13.0
pip install Pillow==10.3.0
```

**Linux only** — install these system packages first:

```bash
sudo apt-get install python3-tk python3-dev scrot
```

**macOS only** — grant Accessibility & Camera permissions:  
`System Preferences → Security & Privacy → Accessibility → add Terminal / VS Code`

---

### Step 5 — Run the project

```bash
python main.py
```

Or press **F5** inside VS Code (uses `.vscode/launch.json`).

---

## 🎮 Keyboard Controls

| Key | Action |
|-----|--------|
| `C` | Start / restart calibration |
| `R` | Reset smoothing filters |
| `D` | Toggle debug HUD overlay |
| `Q` or `Esc` | Quit the application |

---

## 🎯 Calibration Guide

**Calibration is required for accurate cursor control.**

1. Press **`C`** in the camera window.
2. Five yellow dots will appear on the preview window one by one.
3. Look steadily at each dot until the green progress bar fills up.
4. Calibration data is saved to `calibration/calibration_data.npy` automatically.
5. On subsequent runs, calibration loads automatically — skip with `Tracking` mode.

> 💡 Tip: Sit still, keep your head straight, and ensure good lighting on your face.

---

## 🧠 How It Works — Algorithm Summary

### 1. Face & Landmark Detection
MediaPipe FaceMesh detects **468 facial landmarks** + **10 iris landmarks** per frame.  
All coordinates are normalised to [0, 1].

### 2. Gaze Ratio (Head-Pose Invariant)
```
gaze_x = (iris_x - eye_left_x) / (eye_right_x - eye_left_x)
gaze_y = (iris_y - eye_top_y)  / (eye_bottom_y - eye_top_y)
```
Result: 0.0 = far left/up, 0.5 = centre, 1.0 = far right/down

### 3. Smoothing Pipeline
```
raw gaze → Dead-zone filter → EMA smoother → Kalman filter → smoothed gaze
```

### 4. Calibration (Affine Transform)
5-point least-squares fit:
```
[screen_x, screen_y] = [gaze_x, gaze_y, 1] @ A   (A is 3×2 matrix)
```

### 5. Blink Detection (Eye Aspect Ratio)
```
EAR = eye_height / eye_width
EAR < 0.21 for 3+ frames → blink detected
Single blink → left click | Double blink → double click
```

---

## 🐛 Common Problems & Fixes

| Problem | Likely Cause | Fix |
|---------|-------------|-----|
| `Cannot open camera` | Wrong camera index | Change `CAMERA_INDEX` in `config/settings.py` to `1` or `2` |
| Cursor shaking badly | Too much noise | Lower `EMA_ALPHA` (e.g. `0.08`) in `settings.py` |
| Cursor too slow / laggy | Smoothing too heavy | Raise `EMA_ALPHA` (e.g. `0.25`) |
| Cursor drifts without moving eyes | Dead-zone too small | Raise `DEAD_ZONE` (e.g. `0.04`) |
| No face detected | Poor lighting | Add a light source facing your face |
| Blink clicks accidentally | EAR threshold wrong | Raise `EAR_THRESHOLD` (e.g. `0.25`) |
| `ModuleNotFoundError` | Wrong venv active | Run `venv\Scripts\activate` then retry |
| Cursor only moves in small area | Not calibrated | Press `C` and complete calibration |

---

## ⚡ Performance Optimisation Tips

1. **Reduce frame resolution** — Change `FRAME_WIDTH=480`, `FRAME_HEIGHT=360` for faster processing.
2. **Disable landmark drawing** — Set `SHOW_LANDMARKS=False` in `settings.py`.
3. **Use `refine_landmarks=False`** if iris tracking is fast enough without it.
4. **Run on GPU** — MediaPipe auto-detects GPU; ensure CUDA drivers are installed.
5. **Lower `MAX_FACES=1`** — Already default; never set higher for single-user use.

---

## 🚀 Future Improvements

- [ ] **Deep learning gaze estimation** — Replace ratio method with a CNN (MPIIGaze dataset)
- [ ] **Head pose compensation** — Use PnP solver + rotation matrix to cancel head tilt
- [ ] **Scroll via eye region** — Look at screen edges to trigger scrolling
- [ ] **Dwell clicking** — Auto-click after holding gaze on one point for N seconds
- [ ] **Multi-monitor support** — Extend coordinate mapping across display boundaries
- [ ] **Real-time model fine-tuning** — Online calibration that adapts as you use it
- [ ] **GUI settings panel** — Tkinter/PyQt panel to adjust parameters without editing code

---

## 📋 Requirements

```
opencv-python==4.9.0.80
mediapipe==0.10.14
pyautogui==0.9.54
numpy==1.26.4
scipy==1.13.0
Pillow==10.3.0
```

Python **3.10** or **3.11** recommended.

---

## 👨‍💻 Author Notes

Built as a B.Tech computer vision project demonstrating:
- Real-time video processing with OpenCV
- Facial landmark detection with MediaPipe
- Signal filtering (EMA + Kalman)
- Affine coordinate transformation via least squares
- System-level OS mouse control with PyAutoGUI
