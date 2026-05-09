import asyncio
import os
import cv2
import numpy as np
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.capture import CaptureManager
from app.db import init_db, AsyncSessionLocal, IncidentRecord
from app.detect import detect_fire, detect_ppe
from app.utils import draw_detections, encode_jpeg
from app.worker import DetectionWorker
from app.ws import active_ws

from sqlalchemy import select


capture = CaptureManager()
worker: DetectionWorker | None = None
latest_overlays: dict[str, bytes] = {}


def _placeholder_frame(text: str = "Awaiting feed") -> bytes:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (10, 10, 14)
    cv2.putText(frame, text, (160, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 70), 1)
    return encode_jpeg(frame)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global worker
    await init_db()

    # Auto-register cameras from env
    cam_source = os.getenv("CAMERA_SOURCE", "")
    if cam_source:
        capture.add_camera("1", cam_source)
        print(f"[cctv] Camera 1 → {cam_source}")
    for i in range(2, 5):
        src = os.getenv(f"CAMERA_SOURCE_{i}", "")
        if src:
            capture.add_camera(str(i), src)
            print(f"[cctv] Camera {i} → {src}")

    worker = DetectionWorker(capture)
    asyncio.create_task(worker.run())
    yield


app = FastAPI(title="CCTV Safety", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/cameras")
async def list_cameras():
    return list(capture._buffers.keys())


@app.post("/cameras")
async def add_camera(camera_id: str, source: str):
    capture.add_camera(camera_id, source)
    return {"status": "ok", "camera_id": camera_id}


@app.delete("/cameras/{camera_id}")
async def remove_camera(camera_id: str):
    capture.remove_camera(camera_id)
    return {"status": "ok"}


@app.get("/stream/{camera_id}")
async def stream(camera_id: str):
    async def generate():
        while True:
            fb = capture.get_frame(camera_id)
            if fb is not None:
                fire_dets = detect_fire(fb.frame, conf=0.3)
                ppe_dets = [d for d in detect_ppe(fb.frame, conf=0.5) if d["class_name"].lower() not in ("person", "people")]
                annotated = draw_detections(fb.frame, fire_dets + ppe_dets)
                jpg = encode_jpeg(annotated)
                latest_overlays[camera_id] = jpg
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            else:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + _placeholder_frame() + b"\r\n")
            await asyncio.sleep(0.05)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/incidents")
async def list_incidents(limit: int = 50):
    async with AsyncSessionLocal() as session:
        stmt = (
            select(IncidentRecord)
            .order_by(IncidentRecord.ts_last.desc())
            .limit(limit)
        )
        result = await session.execute(stmt)
        rows = result.scalars().all()
        return [
            {
                "id": r.id,
                "camera_id": r.camera_id,
                "class_name": r.class_name,
                "confidence": r.confidence,
                "severity": r.severity,
                "ts_start": r.ts_start.isoformat(),
                "ts_last": r.ts_last.isoformat(),
                "resolved": r.resolved,
            }
            for r in rows
        ]


@app.websocket("/ws/alerts")
async def alerts(ws: WebSocket):
    await ws.accept()
    active_ws.append(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        active_ws.remove(ws)



