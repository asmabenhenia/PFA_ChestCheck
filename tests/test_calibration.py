import numpy as np
import pytest

from src.calibration import apply_platt, ece, fit_platt, fit_temperature, sigmoid
from src.metrics import bootstrap_auroc_all


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    z_true = rng.normal(0, 1.5, (20000, 1))
    Y = (rng.random((20000, 1)) < sigmoid(z_true)).astype(float)
    assert fit_temperature(Y, 3 * z_true) == pytest.approx(3.0, rel=0.15)  # logits 3x too large


def test_ece_perfect_and_bad():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1]); assert ece(y, np.where(y == 1, 0.99, 0.01)) < 0.02
    assert ece(np.zeros(100), np.full(100, 0.9)) == pytest.approx(0.9)


def test_bootstrap_all_shape():
    rng = np.random.default_rng(1)
    Y = (rng.random((120, 3)) < 0.4).astype(float); P = rng.random((120, 3))
    assert bootstrap_auroc_all(Y, [P, P], np.repeat(np.arange(30), 4), n_boot=5).shape == (5, 2, 3)


def test_platt_removes_a_constant_shift():
    rng = np.random.default_rng(2)
    z = rng.normal(0, 1.5, (20000, 1))
    Y = (rng.random((20000, 1)) < sigmoid(z)).astype(float)
    a, b = fit_platt(Y, z + 2.0)  # logits shifted up by 2, like a weighted loss does
    assert b[0] == pytest.approx(-2.0, abs=0.2) and a[0] == pytest.approx(1.0, abs=0.1)
    assert ece(Y[:, 0], apply_platt(z + 2.0, (a, b))[:, 0]) < 0.02
