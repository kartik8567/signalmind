import numpy as np
import pytest

from signalmind.detection import Detection, LaneMap, parse_boxes
from signalmind.pipeline import JunctionCamera

LANES = LaneMap.from_yaml("configs/junction.yaml")
SHAPE = (480, 640, 3)


def box_at(x, y, w=40, h=30):
    """A box whose bottom centre is at normalised (x, y)."""
    cx, by = x * 640, y * 480
    return [cx - w / 2, by - h, cx + w / 2, by]


def test_parse_boxes_keeps_only_vehicles_above_confidence():
    xyxy = np.array([box_at(0.5, 0.2), box_at(0.5, 0.2), box_at(0.5, 0.2), box_at(0.5, 0.2)])
    cls = np.array([2, 0, 5, 3])  # car, person, bus, motorcycle
    conf = np.array([0.9, 0.95, 0.8, 0.2])
    d = parse_boxes(xyxy, cls, conf, min_conf=0.3)
    assert [x.kind for x in d] == ["car", "bus"]


def test_vehicles_are_assigned_to_the_right_approach():
    assert LANES.approach_of((0.5 * 640, 0.2 * 480), SHAPE) == "north"
    assert LANES.approach_of((0.8 * 640, 0.5 * 480), SHAPE) == "east"
    assert LANES.approach_of((0.5 * 640, 0.9 * 480), SHAPE) == "south"
    assert LANES.approach_of((0.1 * 640, 0.5 * 480), SHAPE) == "west"
    assert LANES.approach_of((0.1 * 640, 0.1 * 480), SHAPE) is None  # corner: not a queue


def test_queues_are_weighted_by_vehicle_type():
    dets = [
        Detection("car", 0.9, tuple(box_at(0.5, 0.2))),
        Detection("bus", 0.9, tuple(box_at(0.5, 0.3))),
        Detection("motorcycle", 0.9, tuple(box_at(0.8, 0.5))),
    ]
    q = LANES.queues_pcu(dets, SHAPE)
    assert q["north"] == pytest.approx(4.0)
    assert q["east"] == pytest.approx(0.5)
    assert q["south"] == 0 and q["west"] == 0


class FakeDetector:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, frame):
        return self.dets


def test_camera_gives_more_green_to_the_busier_approach():
    dets = [Detection("car", 0.9, tuple(box_at(0.5, 0.05 + 0.03 * i))) for i in range(10)]
    dets += [Detection("car", 0.9, tuple(box_at(0.8, 0.5)))]
    cam = JunctionCamera(LANES, detector=FakeDetector(dets))
    frame = np.zeros(SHAPE, np.uint8)
    r = cam.read(frame)
    assert r["counts"]["north"] == 10 and r["counts"]["east"] == 1
    assert r["green_s"]["north"] > r["green_s"]["east"] > 0
    assert r["green_s"]["south"] == 0  # empty: skipped
    assert cam.annotate(frame, r).shape == SHAPE
