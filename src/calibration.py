"""Temperature scaling and calibration error (numpy + scipy only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def bce(Y, z, T: float) -> float:
    """Plain (unweighted) binary cross-entropy of sigmoid(z / T)."""
    p = np.clip(sigmoid(z / T), 1e-7, 1 - 1e-7)
    return float(-np.mean(Y * np.log(p) + (1 - Y) * np.log(1 - p)))


def fit_temperature(Y, z) -> float:
    """One temperature for all 14 pathologies, fitted on VALIDATION logits only."""
    res = minimize_scalar(lambda lt: bce(Y, z, np.exp(lt)), bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def ece(y, p, n_bins: int = 10) -> float:
    """Expected calibration error: bins weighted by size, |observed - predicted|."""
    bins = np.minimum((np.asarray(p) * n_bins).astype(int), n_bins - 1)
    y = np.asarray(y); p = np.asarray(p); total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def mean_ece(Y, P, n_bins: int = 10) -> float:
    return float(np.mean([ece(Y[:, k], P[:, k], n_bins) for k in range(Y.shape[1])]))


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    bins = np.minimum((np.asarray(p) * n_bins).astype(int), n_bins - 1)
    y = np.asarray(y); p = np.asarray(p); rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append((b, int(m.sum()), float(p[m].mean()), float(y[m].mean())))
    return pd.DataFrame(rows, columns=["bin", "n", "predicted", "observed"])


def fit_platt(Y, z):
    """Per-pathology scaling p = sigmoid(a*z + b), fitted on VALIDATION logits only.
    Unlike one temperature, the bias b can undo the upward shift caused by the weighted loss.
    (An extension beyond the spec, reported next to temperature scaling.)"""
    from sklearn.linear_model import LogisticRegression

    a, b = np.ones(z.shape[1]), np.zeros(z.shape[1])
    for k in range(z.shape[1]):
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, [k]], Y[:, k])
        a[k], b[k] = lr.coef_[0, 0], lr.intercept_[0]
    return a, b


def apply_platt(z, ab):
    a, b = ab
    return sigmoid(z * a + b)
