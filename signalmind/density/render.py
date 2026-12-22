"""Synthetic camera frames of one approach, labelled with how congested it is.

Real labelled junction footage is scarce, so the density CNN is first trained on frames drawn
here: a road seen from a pole camera, vehicles of each type queued back from the stop line in
perspective, with random lighting, shadows, blur and sensor noise. The model can then be
fine-tuned on real frames (any folder of images sorted into empty/low/medium/high).
"""

from __future__ import annotations

import cv2
import numpy as np

from signalmind.config import PCU, TrafficMix

# Vehicle size on the road (width, length) relative to the road width.
_SIZE = {"car": (0.34, 0.20), "motorcycle": (0.12, 0.10), "bicycle": (0.10, 0.10), "bus": (0.40, 0.50), "truck": (0.40, 0.42)}
_BODY = [(40, 40, 200), (200, 200, 200), (30, 30, 30), (180, 120, 40), (60, 160, 60), (20, 180, 230), (230, 230, 230)]


def density_class(total_pcu: float) -> int:
    """0 empty, 1 low, 2 medium, 3 high (thresholds in PCU waiting on the approach)."""
    if total_pcu < 0.5:
        return 0
    if total_pcu <= 4:
        return 1
    if total_pcu <= 10:
        return 2
    return 3


def _road_x(y: float, size: int) -> tuple[float, float]:
    """Left and right road edge at row y: wide near the camera (bottom), narrow far away."""
    t = y / size
    half = size * (0.16 + 0.30 * t)
    return size / 2 - half, size / 2 + half


def render_approach(kinds: list[str], rng: np.random.Generator, size: int = 96) -> np.ndarray:
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = rng.integers(60, 120, 3)  # verge / pavement
    poly = np.array(
        [[_road_x(0, size)[0], 0], [_road_x(0, size)[1], 0], [_road_x(size, size)[1], size], [_road_x(size, size)[0], size]],
        np.int32,
    )
    grey = int(rng.integers(55, 95))
    cv2.fillPoly(img, [poly], (grey, grey, grey))
    # lane divider and stop line
    for y in range(0, size, 10):
        cv2.line(img, (size // 2, y), (size // 2, y + 5), (210, 210, 210), 1)
    cv2.line(img, (int(_road_x(size - 4, size)[0]), size - 4), (int(_road_x(size - 4, size)[1]), size - 4), (230, 230, 230), 2)

    # queue vehicles back from the stop line, two lanes, in perspective
    lane_y = [size - 6.0, size - 6.0]
    for kind in kinds:
        lane = int(rng.integers(0, 2))
        if kind in ("motorcycle", "bicycle") and rng.random() < 0.5:
            lane = int(np.argmax(lane_y))
        y = lane_y[lane]
        left, right = _road_x(y, size)
        road_w = right - left
        w_rel, l_rel = _SIZE[kind]
        w, l = w_rel * road_w, max(2.0, l_rel * road_w)
        if y - l < 2:
            continue  # queue runs past the top of the frame
        cx = left + road_w * (0.27 if lane == 0 else 0.73) + rng.normal(0, road_w * 0.03)
        x1, y1, x2, y2 = int(cx - w / 2), int(y - l), int(cx + w / 2), int(y)
        colour = tuple(int(c) for c in _BODY[int(rng.integers(len(_BODY)))])
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, -1)
        if kind in ("car", "bus", "truck"):  # windscreen
            cv2.rectangle(img, (x1 + 1, y1 + 1), (x2 - 1, y1 + max(1, int(l * 0.25))), (25, 25, 35), -1)
        lane_y[lane] = y - l - max(1.0, 0.04 * road_w)

    # lighting, shadow, blur and noise
    if rng.random() < 0.5:  # a building or tree shadow across the road
        shade = img.copy()
        sx = int(rng.integers(0, size))
        cv2.rectangle(shade, (sx, 0), (min(size, sx + int(rng.integers(8, 30))), size), (0, 0, 0), -1)
        img = cv2.addWeighted(shade, 0.4, img, 0.6, 0)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.55, 1.35) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def sample_queue(rng: np.random.Generator, mix: TrafficMix | None = None) -> list[str]:
    mix = mix or TrafficMix()
    kinds = list(mix.shares)
    p = np.array([mix.shares[k] for k in kinds])
    n = int(rng.choice([0, rng.integers(1, 5), rng.integers(4, 11), rng.integers(9, 22)]))
    return [kinds[i] for i in rng.choice(len(kinds), size=n, p=p / p.sum())]


def make_dataset(n: int, seed: int = 0, size: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """n frames, their density class and the PCU actually visible in each."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, size, size, 3), np.uint8)
    y = np.zeros(n, np.int64)
    pcu = np.zeros(n, np.float32)
    for i in range(n):
        kinds = sample_queue(rng)
        X[i] = render_approach(kinds, rng, size)
        # label by the whole queue: a queue that runs out of the frame is "high" by definition
        pcu[i] = sum(PCU[k] for k in kinds)
        y[i] = density_class(pcu[i])
    return X, y, pcu
