import json
import time
from datetime import datetime, timezone


DEDUP_IOU = 0.5
DEDUP_WINDOW_S = 10

FIRE_CLASSES = {"fire", "smoke"}
PPE_CLASSES = {"boots", "helmet", "person", "people", "safety vest"}


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0


def is_duplicate(new_det: dict, recent_incidents: list[dict]) -> bool:
    now = time.time()
    for inc in recent_incidents:
        if inc["class_name"] != new_det["class_name"]:
            continue
        if now - inc["ts_last"].timestamp() > DEDUP_WINDOW_S:
            continue
        if iou(new_det["bbox"], inc["bbox"]) > DEDUP_IOU:
            return True
    return False


def evaluate_severity(detection: dict) -> str:
    name = detection["class_name"].lower()
    conf = detection["confidence"]
    if name == "fire":
        return "HIGH" if conf > 0.6 else "MEDIUM"
    if name == "smoke":
        return "MEDIUM"
    if name in ("helmet", "boots", "safety vest"):
        return "MEDIUM"
    if name in ("person", "people"):
        return "LOW"
    return "LOW"


def should_create_incident(detection: dict) -> bool:
    name = detection["class_name"].lower()
    conf = detection["confidence"]
    if name == "fire":
        return conf > 0.3
    if name == "smoke":
        return conf > 0.4
    if name in ("helmet", "boots", "safety vest"):
        return conf > 0.5
    return False


def build_incident(detection: dict, camera_id: str) -> dict:
    now = datetime.now(timezone.utc)
    return {
        "camera_id": camera_id,
        "class_name": detection["class_name"],
        "confidence": detection["confidence"],
        "bbox": detection["bbox"],
        "severity": evaluate_severity(detection),
        "ts_start": now,
        "ts_last": now,
        "resolved": False,
        "payload": json.dumps({"class_id": detection.get("class_id")}),
    }
