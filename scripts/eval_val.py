"""STAGE A (validation only, runs on any PC, no GPU, no images):
temperature + Youden thresholds per run, validation table. Saves results/eval/calibration.json.
python scripts/eval_val.py --ckpt-dir C:\\path\\to\\ckpt
Expected in <ckpt-dir>/<run>/: val_logits.npy and val_rows.npy for the 6 runs."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.calibration import apply_platt, fit_platt, fit_temperature, mean_ece, sigmoid
from src.data import PATHOLOGIES, load_labels_table
from src.metrics import mean_auroc, per_class_auroc, youden_threshold

RUNS = ["resnet50_10", "resnet50_100", "txv_10", "txv_100", "clip_probe_10", "clip_probe_100"]
p = argparse.ArgumentParser()
p.add_argument("--ckpt-dir", required=True)
p.add_argument("--labels", default="results/data/metadata_labels.csv.gz")
p.add_argument("--out", default="results/eval")
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
lab = load_labels_table(a.labels)

cal, table, per_path = {}, [], []
for run in RUNS:
    d = Path(a.ckpt_dir) / run
    z = np.load(d / "val_logits.npy"); rows = np.load(d / "val_rows.npy")
    Y = lab.loc[rows, PATHOLOGIES].to_numpy(np.float32)
    T = fit_temperature(Y, z)
    Pcal = sigmoid(z / T)
    thr = {n: youden_threshold(Y[:, k], Pcal[:, k])[0] for k, n in enumerate(PATHOLOGIES)}
    ab = fit_platt(Y, z); Pp = apply_platt(z, ab)
    cal[run] = {"T": T, "thresholds": thr, "platt": {"a": ab[0].tolist(), "b": ab[1].tolist()}}
    table.append({"run": run, "val_mean_auroc": mean_auroc(Y, z), "T": T,
                  "val_ece_raw": mean_ece(Y, sigmoid(z)), "val_ece_calibrated": mean_ece(Y, Pcal),
                  "val_ece_platt": mean_ece(Y, Pp)})
    per_path.append({"run": run, **dict(zip(PATHOLOGIES, per_class_auroc(Y, z)))})
(out / "calibration.json").write_text(json.dumps(cal, indent=2))
pd.DataFrame(table).round(4).to_csv(out / "val_summary.csv", index=False)
pd.DataFrame(per_path).round(4).to_csv(out / "val_auroc_per_pathology.csv", index=False)
print(pd.DataFrame(table).round(4).to_string(index=False))
print("\nSaved in", out, "- commit calibration.json BEFORE touching the test set.")
