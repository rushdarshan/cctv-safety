import cv2
import numpy as np


LABEL_COLORS = {
    "fire": (0, 0, 255),
    "smoke": (160, 160, 160),
    "helmet": (0, 255, 255),
    "boots": (0, 165, 255),
    "safety vest": (255, 255, 0),
    "person": (0, 255, 0),
    "people": (0, 255, 0),
}


def draw_detections(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        name = det["class_name"]
        conf = det["confidence"]
        color = LABEL_COLORS.get(name.lower(), (0, 200, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            frame, label, (x1 + 2, y1 - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
        )
    return frame


def encode_jpeg(frame: np.ndarray, quality: int = 75) -> bytes:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()
