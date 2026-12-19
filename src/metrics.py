"""Metrics (numpy + scikit-learn only). Y = true 0/1 matrix (N, 14), P = scores (N, 14)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def per_class_auroc(Y, P) -> np.ndarray:
    """AUROC per pathology; NaN when a pathology has only one class in Y."""
    out = np.full(Y.shape[1], np.nan)
    for k in range(Y.shape[1]):
        pos = Y[:, k].sum()
        if 0 < pos < len(Y):
            out[k] = roc_auc_score(Y[:, k], P[:, k])
    return out


def mean_auroc(Y, P) -> float:
    return float(np.nanmean(per_class_auroc(Y, P)))


def threshold_metrics(y, p, thr: float) -> dict:
    """Confusion counts and sensitivity / specificity / precision / F1 for one pathology."""
    y = np.asarray(y) == 1
    pred = np.asarray(p) >= thr
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum()); tn = int((~pred & ~y).sum())
    div = lambda a, b: a / b if b else float("nan")
    sens, spec, prec = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp)
    f1 = div(2 * prec * sens, prec + sens) if not (np.isnan(prec) or np.isnan(sens)) else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": sens, "specificity": spec, "precision": prec, "f1": f1}


def youden_threshold(y, p):
    """Threshold maximizing sensitivity + specificity - 1. Fit on VALIDATION only."""
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    i = int(np.argmax(j))
    return float(thr[i]), float(j[i])


def bootstrap_mean_auroc(Y, preds: list, patient_ids, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """Resample PATIENTS with replacement. The same resamples are used for every model
    in `preds`, so differences between models can be computed on the result.
    Returns an array (n_boot, len(preds)) of mean AUROC values."""
    _, inv = np.unique(np.asarray(patient_ids), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    groups = np.split(order, np.cumsum(counts)[:-1])
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(preds)))
    for b in range(n_boot):
        draw = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in draw])
        for m, P in enumerate(preds):
            out[b, m] = mean_auroc(Y[idx], P[idx])
    return out


def ci95(values) -> tuple:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_auroc_all(Y, preds: list, patient_ids, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """Like bootstrap_mean_auroc but keeps the 14 per-pathology AUROCs.
    Returns (n_boot, n_models, 14); the mean AUROC of a resample is nanmean over axis 2."""
    _, inv = np.unique(np.asarray(patient_ids), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    out = np.full((n_boot, len(preds), Y.shape[1]), np.nan)
    for b in range(n_boot):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        Yb = Y[idx]
        for m, P in enumerate(preds):
            out[b, m] = per_class_auroc(Yb, P[idx])
    return out
