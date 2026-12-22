import numpy as np
import torch

from signalmind.density import CLASSES, DensityEstimator, TrafficDensityCNN, density_class, make_dataset, render_approach
from signalmind.density.train import train


def test_density_classes_follow_the_pcu_thresholds():
    assert [density_class(p) for p in (0, 1, 4, 4.5, 10, 10.5, 30)] == [0, 1, 1, 2, 2, 3, 3]


def test_renderer_makes_camera_sized_frames():
    rng = np.random.default_rng(0)
    img = render_approach(["car", "bus", "motorcycle"], rng)
    assert img.shape == (96, 96, 3) and img.dtype == np.uint8
    busy = render_approach(["car"] * 12, np.random.default_rng(1))
    empty = render_approach([], np.random.default_rng(1))
    assert not np.array_equal(busy, empty)


def test_dataset_covers_every_class():
    _, y, pcu = make_dataset(400, seed=0)
    assert set(np.unique(y)) == set(range(len(CLASSES)))
    assert (pcu[y == 0] == 0).all()


def test_cnn_output_shape():
    net = TrafficDensityCNN()
    out = net(torch.zeros(2, 3, 96, 96))
    assert out.shape == (2, len(CLASSES))


def test_short_training_beats_chance_and_estimator_round_trips(tmp_path):
    X, y, _ = make_dataset(1200, seed=1)
    est, res = train(X, y, epochs=4, batch_size=64, log=lambda *_: None)
    assert res.accuracy > 0.45  # four classes: chance is 25%; the full 10-epoch run reaches about 95%
    path = tmp_path / "cnn.pt"
    est.save(path)
    again = DensityEstimator.load(path)
    assert np.allclose(est.predict(X[:4]), again.predict(X[:4]), atol=1e-5)
    assert 0 <= again.queue_pcu(X[0]) <= 14
