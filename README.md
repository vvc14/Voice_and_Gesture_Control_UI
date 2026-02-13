# Voice & Gesture Control UI

Real-time **hand gesture recognition** and **voice-controlled** interface powered by MediaPipe, Silero VAD, NVIDIA Parakeet ASR, and Smart Turn ML — all streamed over WebSockets to a FastAPI backend.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                     FastAPI Server                       │
│                   (server.py :8000)                       │
│                                                          │
│  ws://host:8000/ws/gestures   ← gesture events           │
│  ws://host:8000/ws/speech     ← speech events            │
│  POST /api/speech             ← final transcripts        │
│  GET  /health                 ← system health            │
│                                                          │
│  Optional Redis pub/sub for multi-instance broadcasting  │
│  Falls back to in-memory fan-out when Redis unavailable  │
└────────────┬──────────────────────────┬──────────────────┘
             │                          │
     ┌───────▼────────┐       ┌────────▼─────────┐
     │ Gesture Client │       │  Speech Client   │
     │  (gesture_     │       │  (speech_        │
     │   client.py)   │       │   client.py)     │
     │                │       │                  │
     │ MediaPipe      │       │ Mic → Silero VAD │
     │ HandLandmarker │       │ → Smart Turn v3  │
     │ + GestureEngine│       │ → NVIDIA Parakeet│
     │ + Cursor Ptr   │       │   ASR (gRPC)     │
     └────────────────┘       └──────────────────┘
```

| File | Role |
|------|------|
| `server.py` | FastAPI + Uvicorn WebSocket server with optional Redis pub/sub |
| `gesture_client.py` | Webcam → MediaPipe hand tracking → gesture recognition → WebSocket |
| `speech_client.py` | Microphone → Silero VAD → Smart Turn EOR → NVIDIA ASR → WebSocket |
| `smart_turn_inference.py` | Silero VAD + Smart Turn v3.2 ONNX inference module |
| `requirements.txt` | Python dependencies |

---

## Features

### Hand Gesture Recognition

Five gestures detected using **thumb-to-finger pinch** mechanics:

| Gesture | Finger Pair | Action |
|---------|-------------|--------|
| **Tap** | Thumb + Index | Quick pinch-release (< 300ms), no movement |
| **Double Tap** | Thumb + Middle | Quick pinch-release (< 300ms) |
| **Pinch Hold** | Thumb + Index | Held > 500ms, no significant movement |
| **Pinch Drag** | Thumb + Index | Pinch while moving hand |
| **Pinch Flick** | Thumb + Index | Fast velocity release |

**Visual Overlays (for testing):**

- **Cursor Pointer** — persistent crosshair at index finger tip (cyan = open, red = pinched) with normalised coordinate readout
- **Tap Markers** — crosshairs at tap locations with coordinate labels (cyan = tap, orange = double-tap), fade after 2s
- **Drag Trails** — green polyline tracing drag path with start/end dots and distance label, persists 2s after release
- **HUD** — real-time gesture state, FPS, pinch distances, velocity, and flash banners

**Cursor tracking** — the `cursor` field in every gesture payload provides normalised `(x, y)` coordinates of the index finger tip, ready for mapping to screen coordinates for mouse control.

### Speech Recognition

Three-stage pipeline, entirely local except for the final ASR call:

1. **Silero VAD** (local, ONNX) — neural voice activity detection on 512-sample chunks at 16 kHz
2. **Smart Turn v3.2** (local, ONNX) — ML end-of-response detection using Whisper Tiny backbone
3. **NVIDIA Parakeet ASR** (cloud gRPC API) — only triggered on confirmed end-of-turn

All models auto-download on first run to `./models/`.

---

## Quick Start

### Prerequisites

- **Python** 3.10+
- **Webcam** (for gesture client)
- **Microphone** (for speech client)
- **NVIDIA API Key** (for speech ASR — [get one free](https://build.nvidia.com/))

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> [!NOTE]
> MediaPipe is pinned to `0.10.21` to avoid the Windows `free` symbol bug in later versions.

### 2. Start the Server

```bash
python server.py
```

The server starts at `http://localhost:8000`. Check `GET /health` to verify.

### 3. Run the Gesture Client

```bash
python gesture_client.py
```

- Opens a webcam window titled **"Gesture Controller"**
- Press **Esc** to quit
- The `hand_landmarker.task` model auto-downloads on first run

### 4. Run the Speech Client (optional)

```bash
# Set your NVIDIA API key
set NVIDIA_API_KEY=nvapi-your-key-here

python speech_client.py
```

---

## API Reference

### WebSocket — Gesture Events

**Endpoint:** `ws://localhost:8000/ws/gestures`

Every frame with a detected hand produces a JSON payload:

```json
{
  "event_id": "evt_a1b2c3d4e5f6",
  "timestamp": "2026-02-13T10:05:23.456789+00:00",
  "success": true,
  "gesture": {
    "type": "tap | double_tap | pinch_hold | pinch_drag | pinch_flick | none",
    "state": "idle | start | active | end",
    "confidence": 0.95,
    "handedness": "Right",
    "target_element_id": null,
    "tracking_data": {
      "landmarks": [
        { "id": 0, "x": 0.54321, "y": 0.67890, "z": -0.01234 }
      ],
      "world_coordinates": {
        "x": 0.45678,
        "y": 0.38012,
        "z": -0.00567
      }
    },
    "interaction_data": {
      "pinch_status": {
        "is_pinched": true,
        "pinch_strength": 0.8742,
        "pinch_distance": 0.02345
      },
      "movement": {
        "origin":   { "x": 0.45678, "y": 0.38012 },
        "current":  { "x": 0.48901, "y": 0.40234 },
        "delta":    { "dx": 0.00312, "dy": -0.00145 },
        "velocity": { "vx": 3.12, "vy": -1.45 }
      },
      "timing": {
        "duration_ms": 245.3,
        "tap_count": 1
      }
    }
  },
  "cursor": {
    "x": 0.45678,
    "y": 0.38012
  }
}
```

#### Key Fields

| Field | Description |
|-------|-------------|
| `gesture.type` | One of: `tap`, `double_tap`, `pinch_hold`, `pinch_drag`, `pinch_flick`, `none` |
| `gesture.state` | Lifecycle: `idle` → `start` → `active` → `end` |
| `cursor.x`, `cursor.y` | Normalised index finger tip position (0.0–1.0), for mouse cursor mapping |
| `pinch_status.is_pinched` | Whether thumb-to-finger distance is below the pinch threshold |
| `pinch_status.pinch_strength` | 0.0 (open) → 1.0 (fully pinched) |
| `movement.delta` | Per-frame index finger displacement (normalised) |
| `movement.velocity` | Velocity in normalised units × 1000 |
| `timing.duration_ms` | Time since pinch started |
| `tracking_data.landmarks` | All 21 MediaPipe hand landmarks with `id`, `x`, `y`, `z` |

### WebSocket — Speech Events

**Endpoint:** `ws://localhost:8000/ws/speech`

```json
{
  "event_id": "evt_f6e5d4c3b2a1",
  "timestamp": "2026-02-13T10:05:30.123456+00:00",
  "speech": {
    "type": "vad_start | vad_end | smart_turn | transcript",
    "state": "start | processing | final",
    "data": {
      "text": "Hello, can you open the settings?",
      "confidence": 0.94,
      "duration_ms": 2450.0,
      "language": "en-US"
    }
  }
}
```

### REST API — Speech Transcript

**Endpoint:** `POST /api/speech`

```json
{
  "text": "Open the settings menu",
  "confidence": 0.94,
  "language": "en",
  "duration_ms": 1823.5
}
```

### Health Check

**Endpoint:** `GET /health`

```json
{
  "status": "ok",
  "gesture": { "clients": 1, "messages_processed": 4521, "redis": false },
  "speech":  { "clients": 1, "messages_processed": 32, "redis": false }
}
```

---

## Configuration

### Gesture Client (`gesture_client.py`)

| Constant | Default | Description |
|----------|---------|-------------|
| `WS_URL` | `ws://localhost:8000/ws/gestures` | Server WebSocket URL |
| `CAMERA_ID` | `0` | Webcam device index |
| `FPS` | `30` | Target framerate |
| `PINCH_DIST` | `0.055` | Thumb-finger distance to trigger pinch (normalised) |
| `PINCH_EXIT` | `0.085` | Distance to release pinch (hysteresis) |
| `TAP_MAX_TIME` | `0.30` | Max seconds for tap gesture |
| `HOLD_MIN_MS` | `500` | Min milliseconds before hold registers |
| `DRAG_DEADZONE` | `0.015` | Min movement before drag triggers |
| `FLICK_VEL` | `0.030` | Min velocity for flick gesture |

### Speech Client (`speech_client.py`)

| Variable | Default | Description |
|----------|---------|-------------|
| `NVIDIA_API_KEY` | env var | NVIDIA NIM API key |
| `NVIDIA_ASR_URL` | `grpc.nvcf.nvidia.com:443` | NVIDIA Parakeet gRPC endpoint |
| `NVIDIA_FUNC_ID` | `1598d209-…` | Parakeet CTC 1.1B function ID |
| `SAMPLE_RATE` | `16000` | Audio sample rate (Hz) |
| `VAD_THRESHOLD` | `0.45` | Silero VAD speech probability threshold |
| `SMART_TURN_THRESHOLD` | `0.50` | Smart Turn completion probability threshold |

### Server (`server.py`)

| Constant | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8000` | Bind port |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection (optional) |

---

## Project Structure

```
Voice_and_Gesture_Control_UI/
├── server.py                 # FastAPI WebSocket server
├── gesture_client.py         # Hand gesture recognition client
├── speech_client.py          # Voice recognition client
├── smart_turn_inference.py   # Silero VAD + Smart Turn v3 ONNX module
├── requirements.txt          # Python dependencies
└── models/                   # Auto-downloaded ML models
    ├── hand_landmarker.task   # MediaPipe hand landmark model
    ├── silero_vad.onnx        # Silero VAD model
    └── smart-turn-v3.2-cpu.onnx  # Smart Turn v3.2 model
```

---

## Mapping Cursor to Mouse

The `cursor` field provides normalised coordinates `(0.0–1.0)` from the index finger tip. To map to screen pixels:

```python
import ctypes

# Get screen resolution
screen_w = ctypes.windll.user32.GetSystemMetrics(0)
screen_h = ctypes.windll.user32.GetSystemMetrics(1)

# Map cursor to screen
mouse_x = int(cursor["x"] * screen_w)
mouse_y = int(cursor["y"] * screen_h)
```

> [!TIP]
> The webcam image is **mirror-flipped** (`cv2.flip(frame, 1)`), so the cursor moves naturally — move your hand right, cursor moves right.

---

## Known Issues

| Issue | Workaround |
|-------|------------|
| MediaPipe `free` symbol error on Windows (v0.10.22+) | Pinned to `mediapipe==0.10.21` in requirements.txt |
| Pyre2 type-checker false positives for `cv2`, `orjson`, `websockets` | Harmless — these are runtime-installed packages without type stubs |

---

## License

This project is proprietary. All rights reserved.
