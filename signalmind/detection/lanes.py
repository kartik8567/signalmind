"""Which approach a detected vehicle is queuing on, from polygons drawn over the camera view."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from signalmind.config import APPROACHES, PCU
from signalmind.detection.yolo import Detection

COLOURS = {"north": (46, 87, 228), "east": (187, 190, 23), "south": (52, 168, 83), "west": (230, 160, 40)}


@dataclass
class LaneMap:
    # Polygons in normalised image coordinates (0-1), so one map fits any resolution.
    polygons: dict[str, list[tuple[float, float]]]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LaneMap":
        data = yaml.safe_load(Path(path).read_text())
        polys = {a: [tuple(p) for p in data["approaches"][a]] for a in APPROACHES if a in data["approaches"]}
        return cls(polys)

    def _pixels(self, approach: str, shape: tuple[int, ...]) -> np.ndarray:
        h, w = shape[:2]
        return np.array([[x * w, y * h] for x, y in self.polygons[approach]], dtype=np.float32)

    def approach_of(self, point: tuple[float, float], shape: tuple[int, ...]) -> str | None:
        for a in self.polygons:
            if cv2.pointPolygonTest(self._pixels(a, shape), point, False) >= 0:
                return a
        return None

    def assign(self, detections: list[Detection], shape: tuple[int, ...]) -> dict[str, list[Detection]]:
        out: dict[str, list[Detection]] = {a: [] for a in self.polygons}
        for d in detections:
            a = self.approach_of(d.anchor, shape)
            if a is not None:
                out[a].append(d)
        return out

    def queues_pcu(self, detections: list[Detection], shape: tuple[int, ...]) -> dict[str, float]:
        return {a: sum(PCU[d.kind] for d in ds) for a, ds in self.assign(detections, shape).items()}

    def crop(self, frame: np.ndarray, approach: str) -> np.ndarray:
        """The bounding box of one approach's polygon, for the density CNN."""
        x, y, w, h = cv2.boundingRect(self._pixels(approach, frame.shape).astype(np.int32))
        return frame[y : y + h, x : x + w]

    def draw(self, frame: np.ndarray, assigned: dict[str, list[Detection]] | None = None) -> np.ndarray:
        img = frame.copy()
        overlay = img.copy()
        for a in self.polygons:
            pts = self._pixels(a, img.shape).astype(np.int32)
            cv2.fillPoly(overlay, [pts], COLOURS[a])
            cv2.polylines(img, [pts], True, COLOURS[a], 2)
        img = cv2.addWeighted(overlay, 0.18, img, 0.82, 0)
        for a, ds in (assigned or {}).items():
            for d in ds:
                x1, y1, x2, y2 = (int(v) for v in d.box)
                cv2.rectangle(img, (x1, y1), (x2, y2), COLOURS[a], 2)
                cv2.putText(img, d.kind, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOURS[a], 1, cv2.LINE_AA)
        return img
