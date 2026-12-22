"""Train the density CNN on synthetic frames, or fine-tune it on a folder of real ones."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from signalmind.density.model import CLASSES, DensityEstimator, TrafficDensityCNN, to_tensor
from signalmind.density.render import make_dataset


@dataclass
class TrainResult:
    accuracy: float
    confusion: np.ndarray  # rows = true class, columns = predicted
    history: list[dict]


def load_folder(root: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Images sorted into root/empty, root/low, root/medium, root/high."""
    X, y = [], []
    for label, name in enumerate(CLASSES):
        for p in sorted((Path(root) / name).glob("*")):
            img = cv2.imread(str(p))
            if img is not None:
                X.append(cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA))
                y.append(label)
    if not X:
        raise ValueError(f"no images found under {root}/<{'|'.join(CLASSES)}>/")
    return np.stack(X), np.array(y)


def _augment(x: torch.Tensor) -> torch.Tensor:
    flip = torch.rand(x.shape[0]) < 0.5
    x[flip] = x[flip].flip(3)  # mirror left-right: traffic can queue in either lane
    return x


def train(
    X: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 2e-3,
    val_split: float = 0.2,
    seed: int = 0,
    model: TrafficDensityCNN | None = None,
    log=print,
) -> tuple[DensityEstimator, TrainResult]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    n_val = max(1, int(len(X) * val_split))
    val, tr = order[:n_val], order[n_val:]
    Xtr, ytr = to_tensor(X[tr]), torch.from_numpy(y[tr])
    Xva, yva = to_tensor(X[val]), torch.from_numpy(y[val])

    net = model or TrafficDensityCNN()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(tr) + batch_size - 1) // batch_size))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(tr))
        total = 0.0
        for i in range(0, len(tr), batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = _augment(Xtr[idx].clone()), ytr[idx]
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        acc, _ = _evaluate(net, Xva, yva)
        history.append({"epoch": epoch, "loss": total / len(tr), "val_accuracy": acc})
        log(f"epoch {epoch:2d}  loss {total / len(tr):.3f}  val accuracy {acc:.1%}")
    acc, conf = _evaluate(net, Xva, yva)
    return DensityEstimator(net), TrainResult(acc, conf, history)


@torch.no_grad()
def _evaluate(net: nn.Module, X: torch.Tensor, y: torch.Tensor) -> tuple[float, np.ndarray]:
    net.eval()
    pred = torch.cat([net(X[i : i + 256]).argmax(1) for i in range(0, len(X), 256)])
    conf = np.zeros((len(CLASSES), len(CLASSES)), int)
    for t, p in zip(y.numpy(), pred.numpy()):
        conf[t, p] += 1
    return float((pred == y).float().mean()), conf


def train_synthetic(n: int = 6000, epochs: int = 8, seed: int = 0, log=print) -> tuple[DensityEstimator, TrainResult]:
    X, y, _ = make_dataset(n, seed=seed)
    return train(X, y, epochs=epochs, seed=seed, log=log)
