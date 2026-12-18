"""Fine-tuning of ResNet50 and TorchXRayVision DenseNet121 (Step 3).

One call = one configuration (model x 10% or 100%). Same protocol for all:
weighted BCE on logits, Adam, early stopping on validation mean AUROC.
The TEST set is never touched here.
"""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from src.data import (PATHOLOGIES, add_label_columns, build_all, clean_metadata, load_hf_dataset,
                      load_splits, rows_of)
from src.dataset import make_loader
from src.metrics import mean_auroc, per_class_auroc


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def append_run(csv_path, info: dict) -> None:
    """Add a row to runs.csv; a re-run of the same configuration replaces its old row."""
    rows = []
    if Path(csv_path).exists():
        rows = [r for r in csv.DictReader(open(csv_path, newline="")) if r["run"] != info["run"]]
    rows.append({k: str(v) for k, v in info.items()})
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(info))
        wr.writeheader(); wr.writerows(rows)


def build_model(name: str, txv_weights: str):
    """Model with a fresh 14-output head that returns LOGITS."""
    if name == "resnet50":
        import timm
        return timm.create_model("resnet50", pretrained=True, num_classes=len(PATHOLOGIES))
    if name == "txv":
        from src.models import load_txv_densenet121
        model = load_txv_densenet121(weights=txv_weights, device="cpu", return_logits=True)
        model.classifier = nn.Linear(model.classifier.in_features, len(PATHOLOGIES))
        model.apply_sigmoid = False  # make sure forward() returns raw scores
        return model
    raise ValueError(f"Unknown model: {name}")


def get_transform(name: str):
    from src.preprocessing import resnet_transform, txv_transform
    return resnet_transform() if name == "resnet50" else txv_transform()


@torch.no_grad()
def predict(model, loader, device, amp: bool):
    """Return (logits, true labels) as numpy arrays."""
    model.eval()
    L, Y = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        L.append(out.float().cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(L), np.concatenate(Y)


def run(cfg: dict, model_name: str, frac: int, ckpt_dir: str) -> dict:
    name = f"{model_name}_{frac}"
    ckpt_dir = Path(ckpt_dir) / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["amp"]) and device.type == "cuda"

    # --- data: same cleaning + labels as Step 2, then the saved patient splits
    ds, df_raw = load_hf_dataset(cfg["dataset_id"], cfg["dataset_split"])
    splits_csv = Path(cfg["out_dir"]) / "splits.csv"
    if not splits_csv.exists():  # e.g. fresh clone: results/data was not committed
        print("splits.csv not found: rebuilding it (same seed, so identical to Step 2)")
        build_all(df_raw, cfg)
    df, _ = clean_metadata(df_raw, cfg["max_valid_age"])
    df = add_label_columns(df)
    splits, subset = load_splits(splits_csv)
    train_patients = subset if frac == 10 else splits["train"]
    train_df, val_df = rows_of(df, train_patients), rows_of(df, splits["val"])
    weights = json.load(open(Path(cfg["out_dir"]) / "class_weights.json"))
    w = weights["train_10pct" if frac == 10 else "train_100pct"]
    pos_weight = torch.tensor([w[p] for p in PATHOLOGIES], dtype=torch.float32, device=device)
    print(f"[{name}] train images {len(train_df)}, val images {len(val_df)}, device {device}")

    tf = get_transform(model_name)
    train_loader = make_loader(ds, train_df, tf, cfg["batch_size"], True, cfg["num_workers"])
    val_loader = make_loader(ds, val_df, tf, cfg["batch_size"], False, cfg["num_workers"])

    model = build_model(model_name, cfg["txv_weights"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    start_epoch, best, best_epoch, bad = 0, -1.0, -1, 0
    last = ckpt_dir / "last.pt"
    if last.exists():  # resume an interrupted session
        s = torch.load(last, map_location=device)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        start_epoch, best, best_epoch, bad = s["epoch"] + 1, s["best"], s["best_epoch"], s["bad"]
        print(f"[{name}] resumed after epoch {s['epoch']}")

    t0 = time.time()
    for epoch in range(start_epoch, cfg["max_epochs"]):
        model.train()
        running, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(x)
            loss = loss_fn(out.float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            running += loss.item() * len(x); n += len(x)
        logits, Yv = predict(model, val_loader, device, amp)
        score = mean_auroc(Yv, logits)  # sigmoid is monotonic: AUROC on logits is the same
        print(f"[{name}] epoch {epoch + 1}: train loss {running / n:.4f}, val mean AUROC {score:.4f}")
        if score > best:
            best, best_epoch, bad = score, epoch + 1, 0
            torch.save(model.state_dict(), ckpt_dir / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                    "best": best, "best_epoch": best_epoch, "bad": bad}, last)
        if bad >= cfg["patience"]:
            print(f"[{name}] early stop (no improvement for {bad} epochs)")
            break

    # --- final: reload best weights, save validation logits (needed for calibration/thresholds)
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device))
    logits, Yv = predict(model, val_loader, device, amp)
    np.save(ckpt_dir / "val_logits.npy", logits)
    np.save(ckpt_dir / "val_rows.npy", val_df["row"].to_numpy())
    per_class = dict(zip(PATHOLOGIES, [None if np.isnan(v) else float(v) for v in per_class_auroc(Yv, logits)]))

    res_dir = Path("results"); (res_dir / "runs").mkdir(parents=True, exist_ok=True)
    info = {"run": name, "model": model_name, "frac": frac, "seed": cfg["seed"],
            "best_epoch": best_epoch, "best_val_auroc": round(best, 5), "n_train": len(train_df),
            "minutes": round((time.time() - t0) / 60, 1), "ckpt": str(ckpt_dir / "best.pt"),
            "torch": torch.__version__}
    (res_dir / "runs" / f"{name}.json").write_text(json.dumps({**info, "val_auroc_per_pathology": per_class,
                                                                "config": cfg}, indent=2))
    append_run(res_dir / "runs.csv", info)
    (ckpt_dir / "last.pt").unlink(missing_ok=True)  # finished: the big resume file is not needed
    print(json.dumps(info, indent=2))
    return info
