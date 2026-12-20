"""Save the final model as ONE set (spec 8.2): weights + preprocessing recipe + temperature +
per-pathology scaling + 14 thresholds + uncertainty band + pathology order.
python scripts/export_bundle.py --ckpt "C:\\...\\ckpt\\txv_100\\best.pt" --selected txv_100
Output app/model_bundle.pt (about 28 MB; ignored by Git, upload it to the Hugging Face Space)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml

from src.data import PATHOLOGIES

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--selected", default="txv_100")
p.add_argument("--out", default="app/model_bundle.pt")
a = p.parse_args()
cal = json.load(open("results/eval/calibration.json"))[a.selected]
unc = json.load(open("results/eval/uncertainty.json"))
assert unc["model"] == a.selected, "uncertainty.json was made for another model"
T = cal["T"]
zthr = [T * float(np.log(cal["thresholds"][n] / (1 - cal["thresholds"][n]))) for n in PATHOLOGIES]  # in raw logits
import torchxrayvision as xrv
bundle = {
    "model": "TorchXRayVision DenseNet121 fine-tuned on 100% of the training patients (NIH ChestX-ray14)",
    "txv_weights": yaml.safe_load(open("configs/train.yaml"))["txv_weights"],
    "state_dict": torch.load(a.ckpt, map_location="cpu"),
    "pathologies": PATHOLOGIES,
    "preprocessing": "gray 224x224, xrv.datasets.normalize(img, 255), shape (1, 224, 224)",
    "temperature": T, "platt_a": cal["platt"]["a"], "platt_b": cal["platt"]["b"],
    "z_thresholds": zthr, "uncertainty_d": unc["d_logit"],
    "versions": {"torch": torch.__version__, "torchxrayvision": xrv.__version__},
}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
torch.save(bundle, a.out); print("saved", a.out)
