import numpy as np
import pytest

from src.metrics import (bootstrap_mean_auroc, ci95, mean_auroc, per_class_auroc,
                         threshold_metrics, youden_threshold)


def test_worked_example():
    # 1000 images, 50 positive. Flagged: 40 true positives + 20 false positives.
    y = np.array([1] * 50 + [0] * 950)
    p = np.zeros(1000); p[:40] = 1; p[50:70] = 1
    m = threshold_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (40, 20, 10, 930)
    assert m["sensitivity"] == pytest.approx(0.80)
    assert m["specificity"] == pytest.approx(930 / 950)
    assert m["precision"] == pytest.approx(40 / 60)
    assert m["f1"] == pytest.approx(0.7273, abs=1e-3)


def test_auroc_perfect_and_inverted():
    y = np.array([[0], [0], [1], [1]]); p = np.array([[.1], [.2], [.8], [.9]])
    assert per_class_auroc(y, p)[0] == 1.0
    assert per_class_auroc(y, 1 - p)[0] == 0.0
    assert mean_auroc(y, p) == 1.0


def test_youden_perfect_separation():
    thr, j = youden_threshold(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9]))
    assert j == pytest.approx(1.0) and 0.2 < thr <= 0.8


def test_bootstrap_shape_and_seed():
    rng = np.random.default_rng(0)
    Y = (rng.random((200, 3)) < 0.4).astype(float)
    A, B = rng.random((200, 3)), Y + 0.1 * rng.random((200, 3))
    ids = np.repeat(np.arange(50), 4)
    r1 = bootstrap_mean_auroc(Y, [A, B], ids, n_boot=20, seed=1)
    r2 = bootstrap_mean_auroc(Y, [A, B], ids, n_boot=20, seed=1)
    assert r1.shape == (20, 2) and np.array_equal(r1, r2)
    assert r1[:, 1].mean() > r1[:, 0].mean()  # B is almost perfect, A is random
    lo, hi = ci95(r1[:, 0]); assert lo <= hi
