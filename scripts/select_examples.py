"""Pick Grad-CAM examples at RANDOM (seeded, no cherry-picking) from the selected model's test predictions.
Correct and incorrect cases: TP, FP, FN for Effusion and Pneumothorax, TP and FN for Cardiomegaly (8 images).
python scripts/select_examples.py --test-dir <test_out> --selected txv_100"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.calibration import apply_platt, sigmoid
from src.data import PATHOLOGIES, load_labels_table

p = argparse.ArgumentParser()
p.add_argument("--test-dir", required=True); p.add_argument("--selected", required=True)
p.add_argument("--seed", type=int, default=42); p.add_argument("--labels", default="results/data/metadata_labels.csv.gz")
p.add_argument("--cal", default="results/eval/calibration.json"); p.add_argument("--out", default="results/eval/gradcam_examples.csv")
a = p.parse_args()
cal = json.load(open(a.cal))[a.selected]; lab = load_labels_table(a.labels)
d = Path(a.test_dir) / a.selected
z = np.load(d / "test_logits.npy"); rows = np.load(d / "test_rows.npy")
Y = lab.loc[rows, PATHOLOGIES].to_numpy(); P = sigmoid(z / cal["T"])
Pdisp = apply_platt(z, (np.array(cal["platt"]["a"]), np.array(cal["platt"]["b"])))
rng = np.random.default_rng(a.seed); out = []
for name, cats in (("Effusion", ["TP", "FP", "FN"]), ("Pneumothorax", ["TP", "FP", "FN"]), ("Cardiomegaly", ["TP", "FN"])):
    k = PATHOLOGIES.index(name); pred = P[:, k] >= cal["thresholds"][name]; y = Y[:, k] == 1
    masks = {"TP": pred & y, "FP": pred & ~y, "FN": ~pred & y}
    for c in cats:
        i = int(rng.choice(np.flatnonzero(masks[c])))
        out.append({"row": int(rows[i]), "pathology": name, "case": c, "true": int(y[i]),
                    "predicted_flag": bool(pred[i]), "probability_displayed": round(float(Pdisp[i, k]), 3)})
pd.DataFrame(out).to_csv(a.out, index=False); print(pd.DataFrame(out))
