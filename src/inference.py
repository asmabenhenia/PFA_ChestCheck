"""Load the saved model set and turn logits into the decisions shown by the app."""
from __future__ import annotations

import numpy as np

DISCLAIMER = ("Research and learning tool, NOT a medical device. It does not replace a healthcare professional. "
              "Probabilities are statistical estimates learned from one hospital's data (NIH ChestX-ray14).")


def load_bundle(path, device="cpu"):
    """The bundle holds weights, preprocessing recipe, temperature, scaling, thresholds, band and pathology order."""
    import torch
    import torchxrayvision as xrv
    from torch import nn

    b = torch.load(path, map_location="cpu", weights_only=False)
    model = xrv.models.DenseNet(weights=b["txv_weights"])
    model.op_threshs = None
    model.apply_sigmoid = False  # forward() returns raw logits
    model.classifier = nn.Linear(model.classifier.in_features, len(b["pathologies"]))
    model.load_state_dict(b["state_dict"])
    return model.to(device).eval(), b


def decide(z, b: dict) -> list:
    """z: raw logits (14,). Returns rows sorted by probability: pathology, probability, status."""
    z = np.asarray(z, dtype=np.float64)
    p = 1.0 / (1.0 + np.exp(-(np.array(b["platt_a"]) * z + np.array(b["platt_b"]))))
    zthr = np.array(b["z_thresholds"]); d = b["uncertainty_d"]
    rows = []
    for k, name in enumerate(b["pathologies"]):
        if abs(z[k] - zthr[k]) <= d:
            status = "uncertain, medical opinion needed (" + ("above" if z[k] >= zthr[k] else "below") + " threshold)"
        else:
            status = "flagged" if z[k] >= zthr[k] else "not flagged"
        rows.append((name, round(float(p[k]) * 100, 1), status))
    return sorted(rows, key=lambda r: -r[1])
