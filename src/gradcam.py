"""Grad-CAM for the TorchXRayVision DenseNet121 (used by the script and by the app)."""
from __future__ import annotations


def gradcam_map(model, x, k: int):
    """x: (1, 1, 224, 224). Returns (heat map 224x224 in [0,1] as numpy, logits (1, 14) detached).
    Target layer: output of model.features (1024 maps of 7x7), the last convolutional stage.
    Gradients must be enabled (do not call inside torch.no_grad)."""
    import torch.nn.functional as F

    model.zero_grad()
    fmap = model.features(x)
    act = F.relu(fmap)            # not in place, so the gradient is exact
    act.retain_grad()
    logits = model.classifier(F.adaptive_avg_pool2d(act, (1, 1)).flatten(1))
    logits[0, k].backward()
    w = act.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy(), logits.detach()
