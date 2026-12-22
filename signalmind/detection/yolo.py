"""Vehicle detection with YOLOv5 (pretrained on COCO), keeping only road vehicles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# COCO class ids the junction cares about.
COCO_VEHICLES: dict[int, str] = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass(frozen=True)
class Detection:
    kind: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels

    @property
    def anchor(self) -> tuple[float, float]:
        """Bottom centre of the box: where the vehicle touches the road."""
        x1, _, x2, y2 = self.box
        return ((x1 + x2) / 2, y2)


def parse_boxes(xyxy: np.ndarray, cls: np.ndarray, conf: np.ndarray, min_conf: float = 0.0) -> list[Detection]:
    out = []
    for box, c, p in zip(np.asarray(xyxy), np.asarray(cls).astype(int), np.asarray(conf)):
        if c in COCO_VEHICLES and p >= min_conf:
            out.append(Detection(COCO_VEHICLES[c], float(p), tuple(float(v) for v in box)))
    return out


class YoloV5Detector:
    """Wraps an Ultralytics YOLOv5 model. Weights download on first use (yolov5su.pt, about 18 MB)."""

    def __init__(self, weights: str = "yolov5su.pt", conf: float = 0.3, imgsz: int = 640, device: str | None = None):
        from ultralytics import YOLO  # imported here so the rest of the package works without it

        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.predict(
            frame, conf=self.conf, imgsz=self.imgsz, classes=list(COCO_VEHICLES), device=self.device, verbose=False
        )[0]
        b = result.boxes
        return parse_boxes(b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy(), self.conf)
