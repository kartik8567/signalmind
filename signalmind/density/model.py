"""A small CNN that reads how congested an approach is from one camera crop.

It is the cheap partner to YOLOv5: one forward pass per approach instead of per-vehicle
boxes, so it keeps working on a low-power box at the junction, and it does not break down
when vehicles overlap so much that individual boxes are lost.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

CLASSES = ("empty", "low", "medium", "high")
# Typical queue (PCU) for each class, used when the controller runs on the CNN alone.
CLASS_PCU = (0.0, 2.5, 7.0, 14.0)
INPUT_SIZE = 96


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class TrafficDensityCNN(nn.Module):
    def __init__(self, n_classes: int = len(CLASSES), dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(_block(3, 16), _block(16, 32), _block(32, 64), _block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """uint8 BGR images (N, H, W, 3) to normalised float tensors (N, 3, 96, 96)."""
    if images.ndim == 3:
        images = images[None]
    if images.shape[1:3] != (INPUT_SIZE, INPUT_SIZE):
        images = np.stack([cv2.resize(im, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA) for im in images])
    x = torch.from_numpy(images).float().permute(0, 3, 1, 2) / 255.0
    return (x - 0.45) / 0.25


class DensityEstimator:
    def __init__(self, model: TrafficDensityCNN | None = None, device: str = "cpu") -> None:
        self.device = device
        self.model = (model or TrafficDensityCNN()).to(device).eval()

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "DensityEstimator":
        model = TrafficDensityCNN()
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return cls(model, device)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    @torch.no_grad()
    def predict(self, images: np.ndarray) -> np.ndarray:
        """Class probabilities, shape (N, 4)."""
        logits = self.model(to_tensor(images).to(self.device))
        return torch.softmax(logits, dim=1).cpu().numpy()

    def queue_pcu(self, image: np.ndarray) -> float:
        """Expected queue in PCU for one crop: class probabilities times the class's typical PCU."""
        return float(self.predict(image)[0] @ np.array(CLASS_PCU))
