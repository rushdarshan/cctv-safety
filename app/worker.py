import asyncio
import time
from collections import defaultdict

from app.capture import CaptureManager
from app.detect import load_models, detect_fire, detect_ppe
from app.db import AsyncSessionLocal, IncidentRecord
from app.rules import should_create_incident, is_duplicate, build_incident
from app.ws import broadcast


FIRE_SMOOTH_WINDOW = 5
FIRE_SMOOTH_MIN = 3


class DetectionWorker:
    def __init__(
        self,
        capture: CaptureManager,
        fire_threshold: float = 0.3,
        ppe_threshold: float = 0.5,
        poll_interval: float = 0.25,
    ):
        self.capture = capture
        self.fire_threshold = fire_threshold
        self.ppe_threshold = ppe_threshold
        self.poll_interval = poll_interval
        self._recent: list[dict] = []
        self._fire_history: dict[str, list[bool]] = defaultdict(list)

    async def run(self):
        load_models()
        while True:
            for cam_id in list(self.capture._buffers.keys()):
                fb = self.capture.get_frame(cam_id)
                if fb is None:
                    continue
                frame = fb.frame
                fire_dets = detect_fire(frame, conf=self.fire_threshold)
                ppe_dets = detect_ppe(frame, conf=self.ppe_threshold)

                has_fire = any(
                    d["class_name"].lower() in ("fire", "smoke")
                    for d in fire_dets
                )
                h = self._fire_history[cam_id]
                h.append(has_fire)
                if len(h) > FIRE_SMOOTH_WINDOW:
                    h.pop(0)

                fire_confirmed = sum(h) >= FIRE_SMOOTH_MIN

                all_dets = []
                if fire_confirmed:
                    all_dets = fire_dets
                all_dets += [
                    d for d in ppe_dets
                    if d["class_name"].lower() not in ("person", "people")
                ]

                for det in all_dets:
                    if not should_create_incident(det):
                        continue
                    if is_duplicate(det, self._recent):
                        continue
                    incident = build_incident(det, cam_id)
                    await self._persist(incident)
                    await broadcast(incident)
                    self._recent.append(incident)
                self._prune_recent()
            await asyncio.sleep(self.poll_interval)

    def _prune_recent(self):
        cutoff = time.time() - 15
        self._recent = [
            inc for inc in self._recent
            if inc["ts_last"].timestamp() > cutoff
        ]

    async def _persist(self, incident: dict):
        async with AsyncSessionLocal() as session:
            record = IncidentRecord(**incident)
            session.add(record)
            await session.commit()
            incident["id"] = record.id
