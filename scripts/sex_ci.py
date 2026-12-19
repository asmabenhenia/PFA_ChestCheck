"""Sensitivity / specificity by sex WITH 95% patient-bootstrap intervals (selected model, test).
python scripts/sex_ci.py --test-dir <test_out> --selected txv_100"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.calibration import sigmoid
from src.data import PATHOLOGIES, load_labels_table

p = argparse.ArgumentParser()
p.add_argument("--test-dir", required=True); p.add_argument("--selected", required=True)
p.add_argument("--n-boot", type=int, default=1000); p.add_argument("--labels", default="results/data/metadata_labels.csv.gz")
p.add_argument("--cal", default="results/eval/calibration.json"); p.add_argument("--out", default="results/eval")
a = p.parse_args()
FIVE = [l.strip() for l in open("results/data/five_pathologies.txt") if l.strip()]
cal = json.load(open(a.cal))[a.selected]; lab = load_labels_table(a.labels)
d = Path(a.test_dir) / a.selected
z = np.load(d / "test_logits.npy"); rows = np.load(d / "test_rows.npy")
Y = lab.loc[rows, PATHOLOGIES].to_numpy(np.float32)
ids = lab.loc[rows, "patient_id"].to_numpy(); sex = lab.loc[rows, "sex"].to_numpy()
P = sigmoid(z / cal["T"]); thr = np.array([cal["thresholds"][n] for n in PATHOLOGIES])
pred = P >= thr; ks = [PATHOLOGIES.index(n) for n in FIVE]


def rates(idx):
    out = []
    for k in ks:
        y, pr = Y[idx, k] == 1, pred[idx, k]
        out.append((pr[y].mean() if y.any() else np.nan, (~pr[~y]).mean() if (~y).any() else np.nan))
    return np.array(out)  # (5, 2): sensitivity, specificity


rng = np.random.default_rng(0); res, point = {}, {}
for s in ("M", "F"):
    idx_s = np.flatnonzero(sex == s)
    _, inv = np.unique(ids[idx_s], return_inverse=True)
    groups = np.split(idx_s[np.argsort(inv, kind="stable")], np.cumsum(np.bincount(inv))[:-1])
    point[s] = rates(idx_s)
    res[s] = np.stack([rates(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]))
                       for _ in range(a.n_boot)])  # (B, 5, 2)
q = lambda v: np.nanpercentile(v, [2.5, 97.5])
rows_out = []
for i, n in enumerate(FIVE):
    for j, metric in enumerate(("sensitivity", "specificity")):
        for s in ("M", "F"):
            lo, hi = q(res[s][:, i, j])
            rows_out.append({"pathology": n, "metric": metric, "sex": s, "value": point[s][i, j], "ci_lo": lo, "ci_hi": hi})
        diff = res["F"][:, i, j] - res["M"][:, i, j]; lo, hi = q(diff)
        rows_out.append({"pathology": n, "metric": metric, "sex": "F-M", "value": point["F"][i, j] - point["M"][i, j],
                         "ci_lo": lo, "ci_hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)})
df = pd.DataFrame(rows_out).round(4); df.to_csv(Path(a.out) / f"sex_ci_{a.selected}.csv", index=False)
print(df.to_string(index=False))
