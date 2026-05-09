import os
from pathlib import Path
import numpy as np
from ultralytics import YOLO


_APP_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _APP_DIR.parent

FIRE_MODEL_PATH = os.getenv("FIRE_MODEL", str(_PROJECT_DIR / "weights" / "fire.pt"))
PPE_MODEL_PATH = os.getenv("PPE_MODEL", str(_PROJECT_DIR / "weights" / "ppe.pt"))

_fire_model: YOLO | None = None
_ppe_model: YOLO | None = None
_ppe_available: bool = False

FIRE_CLASSES = {0: "Fire", 1: "Smoke"}
PPE_CLASSES = {0: "Boots", 1: "Helmet", 2: "Person", 3: "people", 4: "safety vest"}


def load_models():
    global _fire_model, _ppe_model, _ppe_available
    if _fire_model is None:
        _fire_model = YOLO(FIRE_MODEL_PATH)
    if _ppe_model is None and os.path.exists(PPE_MODEL_PATH):
        _ppe_model = YOLO(PPE_MODEL_PATH)
        _ppe_available = True
    elif _ppe_model is None:
        print(f"[PPE] No model at {PPE_MODEL_PATH} — train with `python -m app.train_ppe`")
        _ppe_available = False


def parse_results(results, class_map: dict | None = None) -> list[dict]:
    dets = []
    for r in results:
        if r.boxes is None:
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)
        names = class_map or r.names
        for b, c, cl in zip(boxes, confs, classes):
            dets.append({
                "bbox": b.tolist(),
                "confidence": float(c),
                "class_id": int(cl),
                "class_name": names.get(int(cl), str(cl)),
            })
    return dets


def detect_fire(frame: np.ndarray, conf: float = 0.25) -> list[dict]:
    if _fire_model is None:
        load_models()
    results = _fire_model(frame, imgsz=640, conf=conf, verbose=False)
    return parse_results(results, FIRE_CLASSES)


def detect_ppe(frame: np.ndarray, conf: float = 0.25) -> list[dict]:
    if _ppe_model is None:
        load_models()
    if not _ppe_available or _ppe_model is None:
        return []
    results = _ppe_model(frame, imgsz=640, conf=conf, verbose=False)
    return parse_results(results, PPE_CLASSES)
