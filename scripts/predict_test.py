"""STAGE B1 (GPU, Kaggle): predict the TEST set, ONCE, for the 6 frozen configurations.
python scripts/predict_test.py --confirm-test-once --ckpt-dir /kaggle/input/<dataset>/ckpt --out-dir /kaggle/working/test_out
Refuses to run twice (lock file) unless --force."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml
from torch import nn

from src.data import (PATHOLOGIES, add_label_columns, build_all, clean_metadata, load_hf_dataset,
                      load_splits, rows_of)
from src.dataset import make_loader
from src.train import build_model, get_transform, predict

RUNS = ["resnet50_10", "resnet50_100", "txv_10", "txv_100", "clip_probe_10", "clip_probe_100"]
p = argparse.ArgumentParser()
p.add_argument("--ckpt-dir", required=True)   # read-only is fine
p.add_argument("--out-dir", required=True)
p.add_argument("--feats", default=None)       # optional clip_feats.npy; otherwise test features are extracted
p.add_argument("--confirm-test-once", action="store_true")
p.add_argument("--force", action="store_true")
a = p.parse_args()
if not a.confirm_test_once:
    sys.exit("Add --confirm-test-once: the test set must be used only once, after everything is frozen.")
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
lock = out / "TEST_DONE.txt"
if lock.exists() and not a.force:
    sys.exit(f"{lock} exists: test predictions were already made. Use --force only if a run crashed.")

cfg = {k: v for f in ("data", "train", "probe") for k, v in yaml.safe_load(open(f"configs/{f}.yaml")).items()}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ds, df_raw = load_hf_dataset(cfg["dataset_id"], cfg["dataset_split"])
if not (Path(cfg["out_dir"]) / "splits.csv").exists():
    build_all(df_raw, cfg)
df, _ = clean_metadata(df_raw, cfg["max_valid_age"]); df = add_label_columns(df)
splits, _ = load_splits(Path(cfg["out_dir"]) / "splits.csv")
test_df = rows_of(df, splits["test"])
test_rows = test_df["row"].to_numpy()
print("test images:", len(test_df))

feats = rows = None
for run in RUNS:
    model_name, frac = run.rsplit("_", 1)
    best = Path(a.ckpt_dir) / run / "best.pt"
    odir = out / run; odir.mkdir(parents=True, exist_ok=True)
    if model_name == "clip_probe":
        if feats is None:
            if a.feats and Path(a.feats).exists():
                feats, rows = np.load(a.feats), np.load(Path(a.feats).with_suffix(".rows.npy"))
            else:
                from src.features import extract_clip_features
                from src.models import load_biomedclip
                m, pre = load_biomedclip(device=device)
                feats = extract_clip_features(m, pre, ds, test_df, out / "clip_test_feats.npy", device, 128)
                rows = test_rows; del m
            feats = feats.astype(np.float32)
            if cfg["l2_normalize"]:
                feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
            pos = {r: i for i, r in enumerate(rows)}
        X = torch.from_numpy(feats[[pos[r] for r in test_rows]]).to(device)
        lin = nn.Linear(feats.shape[1], len(PATHOLOGIES)).to(device)
        lin.load_state_dict(torch.load(best, map_location=device)); lin.eval()
        with torch.no_grad():
            logits = lin(X).cpu().numpy()
    else:
        model = build_model(model_name, cfg["txv_weights"]).to(device)
        model.load_state_dict(torch.load(best, map_location=device))
        loader = make_loader(ds, test_df, get_transform(model_name), cfg["batch_size"], False, cfg["num_workers"])
        logits, _ = predict(model, loader, device, bool(cfg["amp"]))
        del model
    np.save(odir / "test_logits.npy", logits); np.save(odir / "test_rows.npy", test_rows)
    print(run, "done", logits.shape)
lock.write_text("test predictions made once\n")
