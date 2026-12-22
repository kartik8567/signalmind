"""Runs the real YOLOv5 model on a street photo. Needs ultralytics and downloads weights,
so it only runs when SIGNALMIND_YOLO=1 (the Docker image has everything it needs)."""

import os

import cv2
import pytest

pytestmark = [
    pytest.mark.yolo,
    pytest.mark.skipif(os.environ.get("SIGNALMIND_YOLO") != "1", reason="set SIGNALMIND_YOLO=1 to run YOLOv5"),
]


def test_yolov5_finds_the_bus_in_a_street_photo():
    from ultralytics.utils import ASSETS

    from signalmind.detection import YoloV5Detector

    frame = cv2.imread(str(ASSETS / "bus.jpg"))
    dets = YoloV5Detector("yolov5su.pt", conf=0.3).detect(frame)
    kinds = [d.kind for d in dets]
    assert "bus" in kinds
    assert all(k in {"bus", "car", "truck", "motorcycle", "bicycle"} for k in kinds)  # people are filtered out
