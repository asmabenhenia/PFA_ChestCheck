"""STAGE B2 (any PC, no GPU): final test evaluation from the saved logits.
python scripts/eval_test.py --ckpt-dir <val logits folder> --test-dir <test_out> --selected txv_100 [--n-boot 1000]
Thresholds and temperatures come from results/eval/calibration.json (validation only)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibration import apply_platt, mean_ece, reliability_table, sigmoid
from src.data import PATHOLOGIES, load_labels_table
from src.metrics import bootstrap_auroc_all, mean_auroc, threshold_metrics

RUNS = ["resnet50_10", "resnet50_100", "txv_10", "txv_100", "clip_probe_10", "clip_probe_100"]
FIVE = [l.strip() for l in open("results/data/five_pathologies.txt") if l.strip()]
p = argparse.ArgumentParser()
p.add_argument("--test-dir", required=True)
p.add_argument("--selected", required=True)
p.add_argument("--n-boot", type=int, default=1000)
p.add_argument("--labels", default="results/data/metadata_labels.csv.gz")
p.add_argument("--cal", default="results/eval/calibration.json")
p.add_argument("--out", default="results/eval")
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); Path("docs/figures").mkdir(parents=True, exist_ok=True)
cal = json.load(open(a.cal)); lab = load_labels_table(a.labels)

Z, rows = {}, None
for r in RUNS:
    Z[r] = np.load(Path(a.test_dir) / r / "test_logits.npy")
    rr = np.load(Path(a.test_dir) / r / "test_rows.npy")
    assert rows is None or np.array_equal(rows, rr), "test rows differ between runs"
    rows = rr
Y = lab.loc[rows, PATHOLOGIES].to_numpy(np.float32)
ids = lab.loc[rows, "patient_id"].to_numpy(); sex = lab.loc[rows, "sex"].to_numpy()
print("test images:", len(rows), "patients:", len(set(ids)))

print("bootstrap (patients), this can take several minutes ...")
boot = bootstrap_auroc_all(Y, [Z[r] for r in RUNS], ids, a.n_boot, seed=0)  # (B, 6, 14)
mboot = np.nanmean(boot, axis=2)
ci = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5]))

summary, perpath, thr_rows = [], [], []
for m, r in enumerate(RUNS):
    z, T = Z[r], cal[r]["T"]
    Praw, Pcal = sigmoid(z), sigmoid(z / T)
    Pp = apply_platt(z, (np.array(cal[r]["platt"]["a"]), np.array(cal[r]["platt"]["b"])))
    lo, hi = ci(mboot[:, m])
    f1s = []
    for k, n in enumerate(PATHOLOGIES):
        tm = threshold_metrics(Y[:, k], Pcal[:, k], cal[r]["thresholds"][n])
        thr_rows.append({"run": r, "pathology": n, "threshold": cal[r]["thresholds"][n], **tm}); f1s.append(tm["f1"])
        from src.metrics import per_class_auroc
    pc = per_class_auroc(Y, z)
    for k, n in enumerate(PATHOLOGIES):
        l, h = ci(boot[:, m, k]); perpath.append({"run": r, "pathology": n, "auroc": pc[k], "ci_lo": l, "ci_hi": h})
    summary.append({"run": r, "test_mean_auroc": mean_auroc(Y, z), "ci_lo": lo, "ci_hi": hi, "T": T,
                    "ece_raw": mean_ece(Y, Praw), "ece_calibrated": mean_ece(Y, Pcal), "ece_platt": mean_ece(Y, Pp),
                    "macro_f1_14": float(np.nanmean(f1s))})
S = pd.DataFrame(summary); S.round(4).to_csv(out / "test_summary.csv", index=False)
pd.DataFrame(perpath).round(4).to_csv(out / "test_auroc_per_pathology.csv", index=False)
TH = pd.DataFrame(thr_rows); TH.round(4).to_csv(out / "test_thresholded_all.csv", index=False)
TH[TH.pathology.isin(FIVE)].round(4).to_csv(out / "test_confusion_five.csv", index=False)

pairs = []
for i in range(len(RUNS)):
    for j in range(i + 1, len(RUNS)):
        d = mboot[:, i] - mboot[:, j]; lo, hi = ci(d)
        pairs.append({"A": RUNS[i], "B": RUNS[j], "diff_A_minus_B": float(np.nanmean(d)), "ci_lo": lo, "ci_hi": hi,
                      "excludes_zero": bool(lo > 0 or hi < 0)})
pd.DataFrame(pairs).round(4).to_csv(out / "paired_differences.csv", index=False)

# --- performance by sex (selected model)
sel = a.selected; zs, Ts = Z[sel], cal[sel]["T"]; Ps = sigmoid(zs / Ts); srows = []
for s in ("M", "F"):
    mk = sex == s
    b = bootstrap_auroc_all(Y[mk], [zs[mk]], ids[mk], max(200, a.n_boot // 2), seed=1)
    mb = np.nanmean(b[:, 0], axis=1); lo, hi = ci(mb)
    srows.append({"sex": s, "n_images": int(mk.sum()), "mean_auroc": mean_auroc(Y[mk], zs[mk]), "ci_lo": lo, "ci_hi": hi})
    for n in FIVE:
        k = PATHOLOGIES.index(n); tm = threshold_metrics(Y[mk, k], Ps[mk, k], cal[sel]["thresholds"][n])
        srows.append({"sex": s, "pathology": n, "sensitivity": tm["sensitivity"], "specificity": tm["specificity"]})
pd.DataFrame(srows).round(4).to_csv(out / f"sex_{sel}.csv", index=False)

# --- figures
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(RUNS, S.test_mean_auroc, yerr=[S.test_mean_auroc - S.ci_lo, S.ci_hi - S.test_mean_auroc], capsize=4)
ax.set_ylim(0.6, 0.9); ax.set_ylabel("test mean AUROC (95% CI)"); plt.xticks(rotation=30); plt.tight_layout()
plt.savefig("docs/figures/six_configurations.png", dpi=150); plt.close()
fig, axs = plt.subplots(1, len(FIVE), figsize=(4 * len(FIVE), 4))
for ax, n in zip(np.atleast_1d(axs), FIVE):
    k = PATHOLOGIES.index(n)
    abs_ = (np.array(cal[sel]["platt"]["a"]), np.array(cal[sel]["platt"]["b"]))
    for P, lab_ in ((sigmoid(zs), "raw"), (Ps, "after temperature"), (apply_platt(zs, abs_), "per-pathology scaling")):
        t = reliability_table(Y[:, k], P[:, k]); ax.plot(t.predicted, t.observed, "o-", label=lab_)
    ax.plot([0, 1], [0, 1], "k--"); ax.set_title(n); ax.set_xlabel("predicted"); ax.set_ylabel("observed")
np.atleast_1d(axs)[0].legend(); plt.tight_layout(); plt.savefig(f"docs/figures/reliability_{sel}.png", dpi=150); plt.close()
print(S.round(4).to_string(index=False)); print("\nFiles in", out, "and docs/figures")
