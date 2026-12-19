"""Grad-CAM for the selected DenseNet121 (TorchXRayVision). GPU/CPU, needs the images (Kaggle).
python scripts/gradcam.py --ckpt <.../txv_100/best.pt> --examples results/eval/gradcam_examples.csv
Target layer: output of model.features (1024 maps of 7x7), the last convolutional stage."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from src.data import PATHOLOGIES, load_hf_dataset
from src.preprocessing import txv_transform
from src.train import build_model

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--examples", default="results/eval/gradcam_examples.csv")
p.add_argument("--out", default="docs/figures/gradcam")
a = p.parse_args()
Path(a.out).mkdir(parents=True, exist_ok=True)
cfg = {**yaml.safe_load(open("configs/data.yaml")), **yaml.safe_load(open("configs/train.yaml"))}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model("txv", cfg["txv_weights"]); model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
model = model.to(dev).eval()
ds, _ = load_hf_dataset(cfg["dataset_id"], cfg["dataset_split"]); tf = txv_transform()


def cam(x, k):
    fmap = model.features(x)               # (1, 1024, 7, 7)
    act = F.relu(fmap); act.retain_grad()  # not in place, so the gradient is exact
    logits = model.classifier(F.adaptive_avg_pool2d(act, (1, 1)).flatten(1))
    model.zero_grad(); logits[0, k].backward()
    w = act.grad.mean(dim=(2, 3), keepdim=True)
    c = F.relu((w * act).sum(1, keepdim=True))
    c = F.interpolate(c, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    c = (c - c.min()) / (c.max() - c.min() + 1e-8)
    return c.detach().cpu().numpy(), logits.detach()


ex = pd.read_csv(a.examples); fig, axs = plt.subplots(2, 4, figsize=(16, 8.4)); axs = axs.ravel()
for ax, (_, r) in zip(axs, ex.iterrows()):
    img = ds[int(r["row"])]["image"].convert("L").resize((224, 224))
    x = tf(img).unsqueeze(0).to(dev); k = PATHOLOGIES.index(r["pathology"])
    heat, logits = cam(x, k)
    with torch.no_grad():  # sanity: the manual forward must equal the model's own output
        diff = (model(x)[0, k] - logits[0, k]).abs().item()
    assert diff < 1e-2, f"manual forward differs from model forward by {diff}"
    ax.imshow(img, cmap="gray"); ax.imshow(heat, cmap="jet", alpha=0.4); ax.axis("off")
    ax.set_title(f"{r['pathology']} | {r['case']} | p={r['probability_displayed']}", fontsize=10)

plt.tight_layout(); plt.savefig(Path(a.out) / "gradcam_grid.png", dpi=150)
print("saved", Path(a.out) / "gradcam_grid.png", "- look at WHERE the heat is: lungs/heart, or text markers, tubes, borders?")
