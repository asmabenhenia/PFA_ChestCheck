"""One preprocessing function per model, written once, used by training AND the app."""
from __future__ import annotations

import numpy as np


def resnet_transform():
    """ResNet50 (timm): gray -> 3 channels, ImageNet mean/std."""
    from torchvision import transforms as T

    return T.Compose([
        T.Grayscale(num_output_channels=3),
        T.Resize((224, 224)),
        T.ToTensor(),  # 0..255 -> 0..1, shape (3, 224, 224)
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def txv_transform():
    """TorchXRayVision: 1 gray channel, pixels scaled to about [-1024, 1024]."""
    import torch
    import torchxrayvision as xrv

    resize = xrv.datasets.XRayResizer(224)

    def apply(pil_img):
        img = np.asarray(pil_img.convert("L"), dtype=np.float32)
        img = xrv.datasets.normalize(img, 255)  # library's own scaling
        img = img[None, ...]  # (1, H, W)
        if img.shape[-1] != 224 or img.shape[-2] != 224:
            img = resize(img)
        return torch.from_numpy(np.ascontiguousarray(img)).float()

    return apply


def clip_transform():
    """BiomedCLIP: the preprocess returned by open_clip (CLIP mean/std, RGB)."""
    from src.models import load_biomedclip

    model, preprocess = load_biomedclip(device="cpu")
    return model, preprocess
