import cv2
import time
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional


@dataclass
class FrameBuffer:
    timestamp: float
    frame: any


class CaptureManager:
    def __init__(self, max_size: int = 1):
        self._buffers: dict[str, OrderedDict] = {}
        self._caps: dict[str, cv2.VideoCapture] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._running: dict[str, bool] = {}
        self._max_size = max_size

    def add_camera(self, camera_id: str, source: str):
        if camera_id in self._threads:
            return
        self._buffers[camera_id] = OrderedDict()
        self._running[camera_id] = True
        t = threading.Thread(
            target=self._capture_loop,
            args=(camera_id, source),
            daemon=True,
        )
        self._threads[camera_id] = t
        t.start()

    def remove_camera(self, camera_id: str):
        self._running[camera_id] = False
        if camera_id in self._caps:
            self._caps[camera_id].release()

    def get_frame(self, camera_id: str) -> Optional[FrameBuffer]:
        buf = self._buffers.get(camera_id)
        if not buf:
            return None
        try:
            ts, frame = next(reversed(buf.items()))
            return FrameBuffer(timestamp=ts, frame=frame)
        except StopIteration:
            return None

    def _capture_loop(self, camera_id: str, source: str):
        try:
            src = int(source)
        except ValueError:
            src = source
        cap = cv2.VideoCapture(src)
        self._caps[camera_id] = cap
        while self._running.get(camera_id, False):
            ret, frame = cap.read()
            if not ret:
                time.sleep(1)
                continue
            buf = self._buffers[camera_id]
            buf[time.time()] = frame
            while len(buf) > self._max_size:
                buf.pop(next(iter(buf)))
        cap.release()
