"""BiomedCLIP feature extraction: every image goes through the frozen encoder ONCE."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.dataset import make_loader


@torch.no_grad()
def extract_clip_features(model, preprocess, hf_ds, df, out_path, device, batch_size=64):
    """Save a (N, 512) float32 array plus the matching dataset rows. Returns the features."""
    model.eval()
    loader = make_loader(hf_ds, df, preprocess, batch_size=batch_size, shuffle=False)
    feats = []
    for x, _ in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            f = model.encode_image(x.to(device, non_blocking=True))
        feats.append(f.float().cpu().numpy())
    feats = np.concatenate(feats)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, feats)
    np.save(out_path.with_suffix(".rows.npy"), df["row"].to_numpy())
    return feats
