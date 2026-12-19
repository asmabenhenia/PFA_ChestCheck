"""Uncertainty band, set on VALIDATION only (spec: not tuned with test results).
A decision is 'uncertain' when the raw logit lies within +-d of the decision threshold.
python scripts/uncertainty.py --ckpt-dir <ckpt> --selected txv_100 [--target-share 0.20]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data import PATHOLOGIES, load_labels_table

p = argparse.ArgumentParser()
p.add_argument("--ckpt-dir", required=True); p.add_argument("--selected", required=True)
p.add_argument("--target-share", type=float, default=0.20)
p.add_argument("--labels", default="results/data/metadata_labels.csv.gz"); p.add_argument("--cal", default="results/eval/calibration.json")
a = p.parse_args()
cal = json.load(open(a.cal))[a.selected]; lab = load_labels_table(a.labels)
dd = Path(a.ckpt_dir) / a.selected
z = np.load(dd / "val_logits.npy"); rows = np.load(dd / "val_rows.npy"); Y = lab.loc[rows, PATHOLOGIES].to_numpy() == 1
T = cal["T"]; thr = np.array([cal["thresholds"][n] for n in PATHOLOGIES])
zthr = T * np.log(thr / (1 - thr))          # threshold expressed in raw logits
dist = np.abs(z - zthr); pred = z >= zthr


def bal_acc(mask):
    out = []
    for k in range(14):
        m = mask[:, k]; y, pr = Y[m, k], pred[m, k]
        if y.sum() and (~y).sum():
            out.append((pr[y].mean() + (~pr[~y]).mean()) / 2)
    return float(np.mean(out))


base = bal_acc(np.ones_like(Y, dtype=bool)); rows_t = []
for d in np.round(np.arange(0, 2.01, 0.1), 2):
    inside = dist <= d
    rows_t.append({"d": d, "uncertain_share": round(float(inside.mean()), 3), "balanced_acc_outside": round(bal_acc(~inside), 4)})
t = pd.DataFrame(rows_t); print("balanced accuracy with no band:", round(base, 4)); print(t.to_string(index=False))
d_star = float(t.loc[t.uncertain_share >= a.target_share, "d"].iloc[0])
Path("results/eval").mkdir(parents=True, exist_ok=True)
json.dump({"model": a.selected, "d_logit": d_star, "target_share": a.target_share,
           "rule": "uncertain if |raw logit - raw threshold| <= d_logit (set on validation)"},
          open("results/eval/uncertainty.json", "w"), indent=2)
print("chosen d =", d_star, "-> results/eval/uncertainty.json")
