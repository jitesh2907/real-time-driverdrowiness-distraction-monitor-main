# Real-Time Driver Drowsiness & Distraction Monitor

**Live Edge Demo (Vercel):** [https://real-time-driverdrowiness-distracti.vercel.app/](https://real-time-driverdrowiness-distracti.vercel.app/)

A real-time biometric driver monitoring system built with **MediaPipe Tasks (`FaceLandmarker` + `HandLandmarker`)**, **OpenCV**, **FastAPI**, **WebSockets**, **Chart.js**, and **SQLite**, with a **Crisp SaaS Light** telemetry dashboard and zero-backend **WebAssembly edge execution**.

## System Architecture

### 1. Landmark & Blendshape Extraction Pipeline (`pipeline.py`, `geometry.py`, `preprocessing.py`)
- **MediaPipe Tasks Inference Engine**: Uses `mediapipe.tasks.python.vision.FaceLandmarker` (`models/face_landmarker.task`) in `VIDEO` or `LIVE_STREAM` mode to extract 478 3D facial/iris landmarks, 52 ARKit expression blendshapes (`output_face_blendshapes=True`), and 4×4 facial transformation matrices (`output_facial_transformation_matrixes=True`).
- **Blendshape & Matrix Fusion**:
  - Combines pixel-aspect-corrected Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) with `eyeBlinkLeft`, `eyeBlinkRight`, `jawOpen`, `mouthSmileLeft`, and `mouthSmileRight` blendshape probabilities, dynamically shifting weight toward blendshapes during head turns or smiling/laughter to avoid false alarms.
  - Orthonormalizes the 4×4 facial transformation matrix via SVD to extract 3D Pitch, Yaw, and Roll directly without `cv2.solvePnP`.
- **Iris Gaze-Zone & Hand-Near-Face Detection**:
  - Tracks the 10 dedicated iris landmarks (`468..477`) separately from head pose to detect eyes-off-road lap/phone glances (`DOWN_LAP_PHONE`) even at `0°` head yaw, plus cognitive tunnel vision (`< 4 blinks/min` + frozen gaze fixation).
  - Runs gated MediaPipe Tasks `HandLandmarker` (`models/hand_landmarker.task`) when pitch/gaze drops or on a periodic cadence to flag hand-held phone distraction separately from fatigue.
- **Low-Latency Frame Pipeline**: Dedicated camera capture producer thread writes into a single-slot `LatestFrameBuffer` that drops stale unconsumed frames.
- **Night-Driving & Occlusion Robustness**:
  - Monitors Y-channel luminance in YUV space and automatically applies gamma boost + CLAHE in low-light conditions.
  - Detects sunglasses / severe eye occlusion via landmark visibility scores and eye-ROI contrast ratios, gracefully degrading eye-closure weight, shifting priority to head-nodding kinematics (Pitch velocity) and yawn frequency, and surfacing a **Limited Eye Visibility** status badge.

### 2. Personalized Calibration, Adaptive Baseline & Temporal Anomaly Engine (`calibration.py`, `anomaly_engine.py`)
- **3-Second Driver Calibration + Adaptive Drift**: Captures a neutral forward-gaze baseline on session start, filtering transient blinks to compute personal `EAR_baseline` and mounting angle offsets (`pitch_0`, `yaw_0`, `roll_0`), then slowly adapts via EMA to gradual posture shifts over long drives.
- **Microsleep Detector**: Fires `MICROSLEEP_CRITICAL` (Tier 3) when P80 eye closure (`>= 80%`) persists continuously for `> 1.5s`, holding the alarm latched until eyes remain open continuously for `2.0s`.
- **PERCLOS Fatigue Index (60s Sliding Window)**: Computes slow-closure proportion (`>= 80%` closure excluding rapid `<= 400ms` blinks) and triggers progressive warnings at `15%` (Mild Fatigue) and `25%` (High Risk).
- **Yawn Frequency Tracker (3-Minute Window)**: Requires `> 2.5s` sustained jaw opening to filter talking/singing and flags fatigue at `>= 3` yawns within 3 minutes.
- **Distraction & Head-Nod Detector**: Flags `DISTRACTED` when `|Yaw| > 25°` or `Pitch < -20°` for `> 2.5s`, and detects sharp downward pitch oscillations (`head_nod_detected`).
- **Unified Alertness Score (0–100)**: Outputs continuous alertness scoring and discrete states (`CALIBRATING`, `NORMAL`, `MILD_FATIGUE`, `DISTRACTED`, `MICROSLEEP_CRITICAL`).

### 3. Real-Time Backend, Escalating Alerts & Live Dashboard (`server.py`, `runtime.py`, `alerts.py`, `storage.py`)
- **FastAPI + WebSocket Streaming**: Broadcasts live telemetry at `10 Hz` over `/ws/telemetry` alongside a throttled landmark-annotated MJPEG preview at `/video/mjpeg`.
- **Escalating Multi-Modal Alerts**:
  - **Tier 1** (Mild Fatigue / Early Yawning): Subtle amber banner + soft chime.
  - **Tier 2** (Sustained Distraction / High PERCLOS / Head-Nod): Warning banner + voice prompt (`"Eyes on the road"` / `"Fatigue detected, consider a break"`).
  - **Tier 3** (Microsleep Critical): Pulsed alarm tone + flashing red HUD overlay persisting until 2 full seconds of open-eye recovery.
- **Live Telemetry Dashboard & Post-Drive Analytics** (`static/index.html`):
  - Real-time 0–100 **Alertness Gauge** ring and **3D Head-Pose Compass** reticle showing gaze relative to the windshield safe zone.
  - Dual-axis **Chart.js** 5-minute rolling graph plotting Alertness Score and PERCLOS % with pinned vertical event markers for yawns, distractions, head-nods, and microsleeps, plus a **Signal Inspector** toggle comparing Raw Classic EAR/PERCLOS curves directly against the Modern Fused Alertness Score.
  - **SQLite Session Persistence** (`data/driver_monitor.db`) generating **Post-Trip Safety Summaries** (average alertness, peak fatigue window, total distraction duration, event timeline, and simulated **Nearest Rest Stop Suggestion** triggered when alertness drops below `40`).
- **Edge WebAssembly Mode** (`static/edge.html` at `/edge`): Optional browser-side `@mediapipe/tasks-vision` WASM pipeline running inference entirely on-device with zero video leaving the browser.

## Project Structure

```text
├── models/
│   ├── face_landmarker.task
│   └── hand_landmarker.task
├── src/driver_monitor/
│   ├── config.py           # Thresholds, windows, and runtime configuration
│   ├── preprocessing.py    # Low-light YUV CLAHE/gamma & sunglasses occlusion checks
│   ├── geometry.py         # EAR, MAR, blendshape fusion, 4x4 pose matrix extraction
│   ├── pipeline.py         # Producer thread frame buffer & MediaPipe FaceLandmarker
│   ├── calibration.py      # 3-second personalized baseline calibrator
│   ├── anomaly_engine.py   # Multi-window temporal state machine & alertness scorer
│   ├── alerts.py           # Escalating Tier 1/2/3 alert coordinator & local audio
│   ├── storage.py          # SQLite session persistence & post-trip safety report
│   ├── runtime.py          # Background runtime orchestrator
│   ├── server.py           # FastAPI server, WebSocket, MJPEG & session endpoints
│   ├── cli.py              # CLI runner for local telemetry stream & server
│   └── static/
│       ├── index.html      # Live HUD, Chart.js timeline, pose compass & trip summary
│       ├── edge.html       # Zero-backend browser WebAssembly mode
│       └── vendor/         # Vendored Chart.js UMD bundle
├── public/
│   └── index.html          # Vercel static Edge WebAssembly HUD (Crisp SaaS Light + Signal Inspector)
├── scripts/
│   └── vercel_build.sh     # Vercel build script fetching .task models & bundling assets
├── vercel.json             # Vercel static Edge deployment configuration
├── LICENSE                 # MIT License
└── tests/                  # Unit and integration test suite
```

## Vercel Deployment (Zero-Backend Edge Mode)

- **Live Deployment**: [https://real-time-driverdrowiness-distracti.vercel.app/](https://real-time-driverdrowiness-distracti.vercel.app/)

This repository includes [vercel.json](vercel.json), [scripts/vercel_build.sh](scripts/vercel_build.sh), `.vercelignore`, and `public/index.html` configured for static Edge WebAssembly deployment on Vercel:
- Runs `@mediapipe/tasks-vision` (`FaceLandmarker` + `HandLandmarker`) directly in the visitor's browser via WebAssembly—no server GPU/Python runtime required and zero video frames leave the device.
- `vercel.json` invokes `bash scripts/vercel_build.sh` to fetch `face_landmarker.task` and `hand_landmarker.task` from MediaPipe's official CDN and copy `chart.umd.min.js` into `public/` at build time, setting `Permissions-Policy: camera=(self)`.
- Deploy by importing the GitHub repository in Vercel (or running `vercel --prod`).

## Quick Start (Local Python Backend)

```powershell
# Run local real-time CLI telemetry stream with webcam preview
.\.venv\Scripts\python.exe -m driver_monitor.cli --source camera --show

# Run headless synthetic stream benchmark (no webcam required)
.\.venv\Scripts\python.exe -m driver_monitor.cli --source synthetic --no-audio --duration 5

# Start FastAPI + WebSocket + Live HUD server (http://127.0.0.1:8000 and /edge)
.\.venv\Scripts\python.exe -m driver_monitor.cli --serve --source camera --host 127.0.0.1 --port 8000

# Run full test suite
.\.venv\Scripts\pytest.exe -v
```
