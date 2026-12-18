"""Linear probe on frozen BiomedCLIP features (Step 4): one Linear(512 -> 14) layer."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data import (PATHOLOGIES, add_label_columns, build_all, clean_metadata,
                      load_hf_dataset, load_splits, rows_of)
from src.metrics import mean_auroc, per_class_auroc
from src.train import set_seed


def run_probe(cfg: dict, frac: int, ckpt_dir: str, feats_path: str) -> dict:
    name = f"clip_probe_{frac}"
    out_dir = Path(ckpt_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, df_raw = load_hf_dataset(cfg["dataset_id"], cfg["dataset_split"])  # metadata is all we use
    splits_csv = Path(cfg["out_dir"]) / "splits.csv"
    if not splits_csv.exists():
        print("splits.csv not found: rebuilding it (same seed)")
        build_all(df_raw, cfg)
    df, _ = clean_metadata(df_raw, cfg["max_valid_age"])
    df = add_label_columns(df)
    splits, subset = load_splits(splits_csv)
    train_df = rows_of(df, subset if frac == 10 else splits["train"])
    val_df = rows_of(df, splits["val"])
    w = json.load(open(Path(cfg["out_dir"]) / "class_weights.json"))["train_10pct" if frac == 10 else "train_100pct"]
    pos_weight = torch.tensor([w[p] for p in PATHOLOGIES], dtype=torch.float32, device=device)

    feats = np.load(feats_path).astype(np.float32)
    rows = np.load(Path(feats_path).with_suffix(".rows.npy"))
    if cfg["l2_normalize"]:
        feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    pos = np.full(len(df_raw), -1, dtype=np.int64)
    pos[rows] = np.arange(len(rows))

    def get(d):
        idx = pos[d["row"].to_numpy()]
        assert (idx >= 0).all(), "some rows have no extracted features"
        return (torch.from_numpy(feats[idx]).to(device),
                torch.from_numpy(d[PATHOLOGIES].to_numpy(np.float32)).to(device))

    Xtr, Ytr = get(train_df); Xva, Yva = get(val_df)
    print(f"[{name}] train {len(Xtr)}, val {len(Xva)}, device {device}")

    lin = nn.Linear(feats.shape[1], len(PATHOLOGIES)).to(device)  # 512*14+14 = 7,182 parameters
    opt = torch.optim.Adam(lin.parameters(), lr=cfg["lr"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    g = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    best, best_epoch, bad, best_state = -1.0, 0, 0, None
    t0 = time.time()
    for epoch in range(1, cfg["max_epochs"] + 1):
        lin.train()
        perm = torch.randperm(len(Xtr), generator=g).to(device)
        for i in range(0, len(perm), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            opt.zero_grad(); loss_fn(lin(Xtr[b]), Ytr[b]).backward(); opt.step()
        lin.eval()
        with torch.no_grad():
            lv = lin(Xva).cpu().numpy()
        score = mean_auroc(Yva.cpu().numpy(), lv)
        if epoch % 5 == 1:
            print(f"[{name}] epoch {epoch}: val mean AUROC {score:.4f}")
        if score > best:
            best, best_epoch, bad = score, epoch, 0
            best_state = {k: v.clone() for k, v in lin.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"[{name}] early stop at epoch {epoch}")
                break

    lin.load_state_dict(best_state); lin.eval()
    with torch.no_grad():
        lv = lin(Xva).cpu().numpy()
    torch.save(best_state, out_dir / "best.pt")
    np.save(out_dir / "val_logits.npy", lv)
    np.save(out_dir / "val_rows.npy", val_df["row"].to_numpy())
    per_class = dict(zip(PATHOLOGIES, [None if np.isnan(v) else float(v) for v in per_class_auroc(Yva.cpu().numpy(), lv)]))

    info = {"run": name, "model": "clip_probe", "frac": frac, "seed": cfg["seed"], "best_epoch": best_epoch,
            "best_val_auroc": round(best, 5), "n_train": len(train_df),
            "minutes": round((time.time() - t0) / 60, 1), "ckpt": str(out_dir / "best.pt"),
            "torch": torch.__version__}
    res = Path("results"); (res / "runs").mkdir(parents=True, exist_ok=True)
    (res / "runs" / f"{name}.json").write_text(json.dumps({**info, "val_auroc_per_pathology": per_class,
                                                            "config": cfg}, indent=2))
    new = not (res / "runs.csv").exists()
    with open(res / "runs.csv", "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(info))
        if new:
            wr.writeheader()
        wr.writerow(info)
    print(json.dumps(info, indent=2))
    return info
