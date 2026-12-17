"""Run the whole data pipeline:  python scripts/build_data.py [--config configs/data.yaml]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from src.data import build_all, load_hf_dataset

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/data.yaml")
cfg = yaml.safe_load(open(p.parse_args().config))

ds, df_raw = load_hf_dataset(cfg["dataset_id"], cfg["dataset_split"])
print(ds)
print("columns:", df_raw.columns.tolist())
print("first labels:", df_raw["labels"].head(5).tolist())
print("image:", ds[0]["image"].size, ds[0]["image"].mode)

res = build_all(df_raw, cfg)
res["df"].drop(columns=["labels"]).to_csv("data_metadata_clean.csv", index=False)  # gitignored
import json
print(json.dumps(res["summary"], indent=2))
print("Files written in", cfg["out_dir"])
