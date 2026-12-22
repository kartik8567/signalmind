"""Figure for the README: synthetic camera frames with the density CNN's reading of each."""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from signalmind.density import CLASSES, DensityEstimator, make_dataset

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    est = DensityEstimator.load(ROOT / "models" / "density_cnn.pt")
    X, y, pcu = make_dataset(400, seed=123)
    picks = []
    for c in range(len(CLASSES)):
        picks += list(np.where(y == c)[0][:3])
    probs = est.predict(X[picks])
    fig, axes = plt.subplots(len(CLASSES), 3, figsize=(6.4, 8.6), dpi=130)
    for ax, i, p in zip(axes.flat, picks, probs):
        ax.imshow(cv2.cvtColor(X[i], cv2.COLOR_BGR2RGB))
        pred = int(p.argmax())
        ok = pred == y[i]
        ax.set_title(f"{pcu[i]:.1f} PCU waiting\nCNN: {CLASSES[pred]} ({p[pred]:.0%})", fontsize=8,
                     color="#1b7f3b" if ok else "#c0392b")
        ax.axis("off")
    fig.suptitle("Density CNN on unseen camera frames", fontsize=10)
    fig.tight_layout()
    out = ROOT / "results" / "cnn_samples.png"
    fig.savefig(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
