"""Data pipeline (Step 2): labels, cleaning, patient-level split, 10% subset, weights.

Nothing here needs PyTorch, so the functions can be tested with pytest anywhere.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Slot k of every label vector = PATHOLOGIES[k]. Dataset class ID = slot + 1
# (ID 0 is "No Finding", which has no slot: it is derived when all slots are 0).
PATHOLOGIES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural Thickening", "Hernia",
]
NUM_PATHOLOGIES = len(PATHOLOGIES)


def normalize_name(name: str) -> str:
    """'Pleural_Thickening' and 'pleural thickening' give the same key."""
    return re.sub(r"[\s_\-]+", " ", name.strip()).lower()


NAME_TO_SLOT = {normalize_name(n): i for i, n in enumerate(PATHOLOGIES)}


def labels_to_vector(label_ids) -> np.ndarray:
    """[3, 5] -> 14 slots with ones at slots 2 (Effusion) and 4 (Mass).

    Accepts class IDs (ints) or pathology names, because the dataset card is
    contradictory about the format. "No Finding" (ID 0) is ignored.
    """
    if isinstance(label_ids, str):
        label_ids = [s for s in re.split(r"[|,;]", label_ids) if s.strip()]
    y = np.zeros(NUM_PATHOLOGIES, dtype=np.float32)
    for item in label_ids:
        if isinstance(item, str) and not item.strip().lstrip("-").isdigit():
            key = normalize_name(item)
            if key == "no finding":
                continue
            if key not in NAME_TO_SLOT:
                raise ValueError(f"Unknown pathology name: {item!r}")
            y[NAME_TO_SLOT[key]] = 1.0
        else:
            i = int(item)
            if i == 0:
                continue
            if not 1 <= i <= NUM_PATHOLOGIES:
                raise ValueError(f"Label ID out of range: {i}")
            y[i - 1] = 1.0  # ID 1 -> slot 0 (the classic off-by-one)
    return y


# --------------------------------------------------------------------------- #
# Loading and cleaning
# --------------------------------------------------------------------------- #

def load_hf_dataset(dataset_id: str, split: str = "train"):
    """Return (hf_dataset_with_images, metadata_dataframe_without_images).

    df['row'] is the position of each row in the HF dataset, so we can fetch the
    image later without ever keeping the images in a table.
    """
    from datasets import load_dataset

    ds = load_dataset(dataset_id, split=split)
    meta_cols = [c for c in ds.column_names if c != "image"]
    df = ds.select_columns(meta_cols).to_pandas()
    df["row"] = np.arange(len(df))
    return ds, df


def clean_metadata(df: pd.DataFrame, max_valid_age: int = 100):
    """Clean the metadata table. Returns (clean_df, report).

    Decisions (write them in the report):
    - rows without patient_id or labels: dropped
    - duplicates of (patient_id, scan_id): first one kept
    - impossible ages (<0 or > max_valid_age): age set to NaN and flagged.
      Age is never a model input, so the image is kept.
    """
    report = {"rows_in": int(len(df))}
    df = df.copy()
    before = len(df)
    df = df.dropna(subset=["patient_id", "labels"])
    report["dropped_missing"] = int(before - len(df))

    before = len(df)
    df = df.drop_duplicates(subset=["patient_id", "scan_id"], keep="first")
    report["dropped_duplicates"] = int(before - len(df))

    if "age" in df.columns:
        bad = (df["age"] < 0) | (df["age"] > max_valid_age)
        df["age_flag"] = bad
        df.loc[bad, "age"] = np.nan
        report["impossible_ages_flagged"] = int(bad.sum())
    df["patient_id"] = df["patient_id"].astype(str)
    report["rows_out"] = int(len(df))
    report["patients"] = int(df["patient_id"].nunique())
    return df.reset_index(drop=True), report


def add_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add one 0/1 column per pathology and a derived 'No Finding' column."""
    df = df.copy()
    Y = np.stack([labels_to_vector(l) for l in df["labels"]])
    for k, name in enumerate(PATHOLOGIES):
        df[name] = Y[:, k]
    df["No Finding"] = (Y.sum(axis=1) == 0).astype(np.float32)
    return df


# --------------------------------------------------------------------------- #
# Splits (always by patient)
# --------------------------------------------------------------------------- #

def patient_split(patient_ids, seed: int, test_frac: float = 0.2, val_frac: float = 0.2) -> dict:
    """Reproducible patient-level split into train / val / test (lists of IDs)."""
    patients = np.array(sorted(set(map(str, patient_ids))))
    rng = np.random.default_rng(seed)
    patients = patients[rng.permutation(len(patients))]
    n_test = int(round(len(patients) * test_frac))
    test, rest = patients[:n_test], patients[n_test:]
    n_val = int(round(len(rest) * val_frac))
    val, train = rest[:n_val], rest[n_val:]
    return {"train": sorted(train.tolist()), "val": sorted(val.tolist()), "test": sorted(test.tolist())}


def subset_patients(train_patients, frac: float, seed: int) -> list:
    """The 10% condition: a fixed random share of the TRAIN patients."""
    patients = np.array(sorted(train_patients))
    rng = np.random.default_rng(seed + 1)  # +1: independent of the split draw
    n = max(1, int(round(len(patients) * frac)))
    return sorted(rng.choice(patients, size=n, replace=False).tolist())


def rows_of(df: pd.DataFrame, patients) -> pd.DataFrame:
    return df[df["patient_id"].isin(set(patients))]


def prevalence(df: pd.DataFrame) -> pd.Series:
    """Share of images with each pathology (plus No Finding)."""
    return df[PATHOLOGIES + ["No Finding"]].mean().sort_values(ascending=False)


def class_weights(df: pd.DataFrame) -> dict:
    """w_c = N_negative / N_positive, from the given (training) rows only."""
    w = {}
    for name in PATHOLOGIES:
        pos = float(df[name].sum())
        neg = float(len(df) - pos)
        w[name] = neg / pos if pos > 0 else 1.0
    return w


def check_five(five, train_prev: pd.Series, min_prevalence: float) -> None:
    """The 5 in-depth pathologies must exist and reach the prevalence rule on TRAIN."""
    for name in five:
        if normalize_name(name) not in NAME_TO_SLOT:
            raise ValueError(f"Unknown pathology in five_pathologies: {name}")
        real = PATHOLOGIES[NAME_TO_SLOT[normalize_name(name)]]
        if train_prev[real] < min_prevalence:
            raise ValueError(f"{real} has prevalence {train_prev[real]:.3f} < {min_prevalence} on train")


# --------------------------------------------------------------------------- #
# Everything in one call
# --------------------------------------------------------------------------- #

def build_all(df_raw: pd.DataFrame, cfg: dict) -> dict:
    """Clean, label, split, subset, weights; save small files in cfg['out_dir']."""
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]

    df, report = clean_metadata(df_raw, cfg["max_valid_age"])
    df = add_label_columns(df)

    splits = patient_split(df["patient_id"], seed, cfg["split"]["test_frac"], cfg["split"]["val_frac"])
    sub = subset_patients(splits["train"], cfg["subset_frac"], seed)

    train_df = rows_of(df, splits["train"])
    sub_df = rows_of(df, sub)
    train_prev = prevalence(train_df)
    check_five([*cfg["five_pathologies"]], train_prev, cfg["min_prevalence"])

    # patient-level table: which patient is in which split, and in the 10% subset
    sub_set = set(sub)
    rows = [(p, s, p in sub_set) for s, ps in splits.items() for p in ps]
    pd.DataFrame(rows, columns=["patient_id", "split", "in_10pct"]).to_csv(out / "splits.csv", index=False)

    pd.DataFrame({
        "all": prevalence(df), "train": train_prev,
        "val": prevalence(rows_of(df, splits["val"])), "test": prevalence(rows_of(df, splits["test"])),
        "train_10pct": prevalence(sub_df),
    }).to_csv(out / "prevalence.csv")

    (out / "class_weights.json").write_text(json.dumps(
        {"train_100pct": class_weights(train_df), "train_10pct": class_weights(sub_df)}, indent=2))
    df.drop(columns=["labels"]).to_csv(out / "metadata_labels.csv.gz", index=False)
    (out / "five_pathologies.txt").write_text("\n".join(cfg["five_pathologies"]) + "\n")
    summary = {
        **report, "seed": seed,
        "patients": {k: len(v) for k, v in splits.items()}, "patients_10pct": len(sub),
        "images": {"train": len(train_df), "val": len(rows_of(df, splits["val"])),
                   "test": len(rows_of(df, splits["test"])), "train_10pct": len(sub_df)},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return {"df": df, "splits": splits, "subset": sub, "summary": summary}


def load_splits(splits_csv: str | Path):
    """Read splits.csv back: returns (dict of patient lists, list of 10% patients)."""
    t = pd.read_csv(splits_csv, dtype={"patient_id": str})
    splits = {s: g["patient_id"].tolist() for s, g in t.groupby("split")}
    return splits, t.loc[t["in_10pct"], "patient_id"].tolist()


def load_labels_table(path: str | Path) -> pd.DataFrame:
    """Small table (patient_id, sex, age, 14 label columns) indexed by dataset row.
    Lets the evaluation run on any PC without downloading the images."""
    t = pd.read_csv(path, dtype={"patient_id": str})
    return t.set_index("row")
