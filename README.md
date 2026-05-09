# CCTV Safety — Real-Time Fire, Smoke & PPE Detection

Real-time surveillance system with dual-model inference (fire/smoke + PPE detection) and a live dashboard.

## Architecture

```
Camera (webcam/RTSP) → CaptureManager → DetectionWorker → DB + WebSocket → Dashboard
                                          ├── Fire/Smoke model
                                          └── PPE model
```

## Quick Start

```powershell
pip install -r requirements.txt

# Start inference API (port 8000)
$env:CAMERA_SOURCE = "0"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The dashboard runs on a separate Flask frontend on port 5000. Open `http://localhost:5000/dashboard` to view.

## Endpoints

| Route | Description |
|-------|-------------|
| `GET /health` | Health check |
| `GET /cameras` | List registered cameras |
| `POST /cameras?camera_id=1&source=rtsp://...` | Register camera |
| `DELETE /cameras/{id}` | Remove camera |
| `GET /stream/{id}` | MJPEG stream with detection overlays |
| `GET /incidents` | List recent incidents |
| `WS /ws/alerts` | WebSocket — real-time incident push |

## Models

| Model | Weights | Classes |
|-------|---------|---------|
| Fire/Smoke | `weights/fire.pt` | Fire, Smoke |
| PPE | `weights/ppe.pt` | Boots, Helmet, Person, people, safety vest |

### Retrain Fire Model

The bundled fire model is weak (mAP50 0.62). Retrain on a 10k-image dataset:

```powershell
python -m app.train_fire --api_key YOUR_ROBOFLOW_KEY --epochs 100
```

Get a free API key at [Roboflow Universe](https://universe.roboflow.com/sayed-gamall/fire-smoke-detection-yolov11).

### Train PPE Model

```powershell
python -m app.train_ppe --data data/data_simplified.yaml
```

## Project Structure

```
cctv-safety/
├── app/
│   ├── main.py          # FastAPI app (stream, incidents, WebSocket)
│   ├── capture.py       # Threaded camera capture
│   ├── detect.py        # Model loading + inference
│   ├── worker.py        # Async detection loop with temporal smoothing
│   ├── rules.py         # Severity rules, dedup, incident builder
│   ├── db.py            # SQLite/Postgres async models
│   ├── utils.py         # Drawing, JPEG encoding
│   ├── ws.py            # WebSocket broadcast
│   ├── notifier.py      # Telegram/email alerts
│   ├── train_fire.py    # Fire model retraining script
│   └── train_ppe.py     # PPE model training script
├── weights/
│   ├── fire.pt          # Fire/smoke model weights
│   └── ppe.pt           # PPE model weights
├── data/
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## Notes

- **GPU required** for real-time inference. Tested on RTX 4050 (6GB).
- Camera source accepts `0` (webcam index), video file path, or RTSP URL.
- Stream filters out "Person"/"people" detections (noise for security display).
- Fire detection uses temporal smoothing (3/5 frames) to reduce false positives.
