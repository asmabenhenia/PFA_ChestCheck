"""Checks on an uploaded file (spec F5). Pure PIL/numpy: easy to test."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

ALLOWED = {".jpg", ".jpeg", ".png"}
MAX_MB = 10


def validate_file(path, max_mb: float = MAX_MB):
    """Return (PIL gray image or None, errors, warnings). Errors block the analysis."""
    errors, warnings = [], []
    if not path:
        return None, ["No file uploaded."], warnings
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None, ["The file is empty."], warnings
    if os.path.splitext(path)[1].lower() not in ALLOWED:
        return None, ["Unsupported format: use a JPG or PNG image."], warnings
    if os.path.getsize(path) > max_mb * 1024 * 1024:
        return None, [f"The file is too large (limit {max_mb} MB)."], warnings
    try:
        with Image.open(path) as im:
            im.verify()
        img = Image.open(path); img.load()
    except Exception:
        return None, ["The file is corrupted or is not a readable image."], warnings
    w, h = img.size
    if min(w, h) < 64:
        return None, [f"The image is too small ({w}x{h} pixels, minimum 64)."], warnings
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    if np.abs(rgb[..., 0] - rgb[..., 1]).mean() + np.abs(rgb[..., 1] - rgb[..., 2]).mean() > 12:
        warnings.append("The image is in color: it does not look like a chest X-ray. Results may be meaningless.")
    if not 0.6 <= w / h <= 1.6:
        warnings.append("Unusual proportions for a chest X-ray. Results may be meaningless.")
    gray = img.convert("L")
    if np.asarray(gray, dtype=np.float32).std() < 5:
        warnings.append("The image is almost uniform: it does not look like a chest X-ray.")
    return gray, errors, warnings
