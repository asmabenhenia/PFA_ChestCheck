"""Loaders for the two pre-trained models used by ChestCheck (Step 1).

Model B: TorchXRayVision DenseNet121 (chest X-ray specialist)
Model C: BiomedCLIP (biomedical foundation model)

The heavy libraries (torch, torchxrayvision, open_clip) are imported inside the
functions. This lets pytest import this file and test the weight checks even on a
machine where PyTorch is not installed.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# TorchXRayVision DenseNet121
# --------------------------------------------------------------------------- #

# Weights that did NOT see NIH ChestX-ray14 images. Allowed for the main comparison
# (spec section 5.5). Names are the ones accepted by xrv.models.DenseNet(weights=...).
TXV_ALLOWED_WEIGHTS = {
    "densenet121-res224-pc": "PadChest",
    "densenet121-res224-chex": "CheXpert",
    "densenet121-res224-mimic_nb": "MIMIC-CXR",
    "densenet121-res224-mimic_ch": "MIMIC-CXR",
}

# Weights that must NOT be used: they saw NIH data, so the test score would be
# dishonest (data leakage).
TXV_EXCLUDED_WEIGHTS = {
    "densenet121-res224-all": "trained on NIH and other datasets",
    "densenet121-res224-nih": "trained on NIH ChestX-ray14",
    "densenet121-res224-rsna": "RSNA challenge; its images are believed to come from NIH (to verify)",
}

# PadChest weights were trained on 14 of the NIH pathology names, which makes the
# backbone a good starting point. Change this only after reading docs/licenses.md.
DEFAULT_TXV_WEIGHTS = "densenet121-res224-pc"

TXV_FEATURE_DIM = 1024  # size of the feature vector before the classification head
NUM_PATHOLOGIES = 14  # the 14 NIH pathologies, "No Finding" is not an output


def check_txv_weights(weights: str) -> str:
    """Return the weights name if it is allowed, otherwise raise a clear error."""
    if weights in TXV_EXCLUDED_WEIGHTS:
        raise ValueError(
            f"'{weights}' is excluded: {TXV_EXCLUDED_WEIGHTS[weights]}. "
            f"Use one of {sorted(TXV_ALLOWED_WEIGHTS)}."
        )
    if weights not in TXV_ALLOWED_WEIGHTS:
        raise ValueError(
            f"Unknown weights '{weights}'. Allowed: {sorted(TXV_ALLOWED_WEIGHTS)}."
        )
    return weights


def get_device():
    """Use the GPU when there is one, otherwise the CPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_txv_densenet121(weights: str = DEFAULT_TXV_WEIGHTS, device=None, return_logits: bool = True):
    """Load TorchXRayVision DenseNet121 with weights that did not see NIH data.

    The weights file (about 30 MB) is downloaded the first time and cached.

    return_logits=True: the model returns raw scores (logits). By default the
    library would return rescaled probabilities because it stores per-pathology
    thresholds; fine-tuning with a BCE-with-logits loss needs the raw scores.

    Input expected by the model: shape (batch, 1, 224, 224), pixel values scaled to
    about [-1024, 1024] with xrv.datasets.normalize(img, 255).
    """
    import torchxrayvision as xrv

    check_txv_weights(weights)
    device = device or get_device()
    model = xrv.models.DenseNet(weights=weights)
    if return_logits:
        model.op_threshs = None  # removes the library's sigmoid + rescaling in forward()
    return model.to(device).eval()


# --------------------------------------------------------------------------- #
# BiomedCLIP
# --------------------------------------------------------------------------- #

BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMEDCLIP_EMBEDDING_DIM = 512  # size of the image embedding (used by the linear probe)


def load_biomedclip(device=None):
    """Load BiomedCLIP through open_clip, frozen, and return (model, preprocess).

    `preprocess` turns a PIL image into the tensor the image encoder expects
    (shape (3, 224, 224), CLIP normalization). Use it for every image, in
    feature extraction and in the application.
    """
    import open_clip

    device = device or get_device()
    model, _preprocess_train, preprocess_val = open_clip.create_model_and_transforms(BIOMEDCLIP_ID)
    for p in model.parameters():
        p.requires_grad = False  # frozen: spec section 7.1
    return model.to(device).eval(), preprocess_val


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def count_parameters(model) -> tuple[int, int]:
    """Return (total parameters, trainable parameters)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def smoke_test(device=None) -> dict:
    """Load both models and run one blank image through each.

    This is the "Done when" check of Step 1: both models load in code and give
    outputs of the expected shape.
    """
    import torch
    from PIL import Image

    device = device or get_device()
    results: dict = {"device": str(device)}

    # TorchXRayVision: a blank image, with values inside the range it expects.
    txv = load_txv_densenet121(device=device)
    x = torch.zeros(2, 1, 224, 224, device=device)
    with torch.no_grad():
        results["txv_weights"] = txv.weights
        results["txv_output_shape"] = tuple(txv(x).shape)  # expected (2, 18)
        results["txv_feature_shape"] = tuple(txv.features2(x).shape)  # expected (2, 1024)
    results["txv_params(total, trainable)"] = count_parameters(txv)

    # BiomedCLIP: a gray RGB image through its own preprocessing.
    clip_model, preprocess = load_biomedclip(device=device)
    batch = preprocess(Image.new("RGB", (224, 224), (128, 128, 128))).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = clip_model.encode_image(batch)
    results["biomedclip_input_shape"] = tuple(batch.shape)  # expected (1, 3, 224, 224)
    results["biomedclip_embedding_shape"] = tuple(embedding.shape)  # expected (1, 512)
    results["biomedclip_params(total, trainable)"] = count_parameters(clip_model)

    for key, value in results.items():
        print(f"{key}: {value}")
    return results
