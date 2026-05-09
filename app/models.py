from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class CameraConfig(BaseModel):
    id: str
    source: str
    label: str = ""
    enabled: bool = True
    fire_threshold: float = 0.6
    ppe_threshold: float = 0.5


class Detection(BaseModel):
    class_name: str
    confidence: float
    bbox: list[float]
    camera_id: str
    timestamp: datetime


class Incident(BaseModel):
    id: Optional[int] = None
    camera_id: str
    class_name: str
    confidence: float
    bbox: list[float]
    severity: str
    ts_start: datetime
    ts_last: datetime
    resolved: bool = False
    metadata: dict = {}
