"""Camera frame in, green times out: the part that would run in the box at the junction."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from signalmind.config import APPROACHES
from signalmind.control import AdaptiveController
from signalmind.detection.lanes import COLOURS, LaneMap


class JunctionCamera:
    """Reads queues from a frame with YOLOv5 (per-vehicle) or the density CNN (per-approach)."""

    def __init__(self, lanes: LaneMap, detector=None, density=None, controller: AdaptiveController | None = None):
        if detector is None and density is None:
            raise ValueError("need a YOLOv5 detector, a density CNN, or both")
        self.lanes = lanes
        self.detector = detector
        self.density = density
        self.controller = controller or AdaptiveController()

    def read(self, frame: np.ndarray) -> dict:
        if self.detector is not None:
            dets = self.detector.detect(frame)
            assigned = self.lanes.assign(dets, frame.shape)
            queues = self.lanes.queues_pcu(dets, frame.shape)
            counts = {a: len(v) for a, v in assigned.items()}
            source = "yolov5"
        else:
            assigned = {}
            queues = {a: self.density.queue_pcu(self.lanes.crop(frame, a)) for a in self.lanes.polygons}
            counts = {}
            source = "density-cnn"
        greens = {a: self.controller.next_green(a, queues, 0.0) for a in self.lanes.polygons}
        return {"source": source, "counts": counts, "queue_pcu": queues, "green_s": greens, "_assigned": assigned}

    def annotate(self, frame: np.ndarray, reading: dict) -> np.ndarray:
        img = self.lanes.draw(frame, reading.get("_assigned"))
        rows = [a for a in APPROACHES if a in reading["queue_pcu"]]
        panel_h = 24 + 22 * len(rows)
        cv2.rectangle(img, (8, 8), (330, 8 + panel_h), (20, 20, 20), -1)
        cv2.putText(img, f"SignalMind ({reading['source']})", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for i, a in enumerate(rows):
            n = reading["counts"].get(a)
            txt = f"{a:<5}  {'' if n is None else f'{n} veh  '}{reading['queue_pcu'][a]:.1f} PCU  -> green {reading['green_s'][a]:.0f} s"
            cv2.putText(img, txt, (16, 48 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOURS[a], 1, cv2.LINE_AA)
        return img


def _public(reading: dict) -> dict:
    return {k: v for k, v in reading.items() if not k.startswith("_")}


def process(source: str | Path, camera: JunctionCamera, out_dir: str | Path, every_n: int = 15) -> list[dict]:
    """Run on an image or a video; writes an annotated copy and readings.json to out_dir."""
    source, out_dir = Path(source), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    readings = []
    image = cv2.imread(str(source)) if source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} else None
    if image is not None:
        r = camera.read(image)
        cv2.imwrite(str(out_dir / f"{source.stem}_annotated.jpg"), camera.annotate(image, r))
        readings.append(_public(r))
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open {source}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(out_dir / f"{source.stem}_annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        i, last = 0, None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % every_n == 0:
                last = camera.read(frame)
                readings.append({"frame": i, "time_s": round(i / fps, 2), **_public(last)})
            writer.write(camera.annotate(frame, last))
            i += 1
        cap.release()
        writer.release()
    (out_dir / "readings.json").write_text(json.dumps(readings, indent=2))
    return readings
