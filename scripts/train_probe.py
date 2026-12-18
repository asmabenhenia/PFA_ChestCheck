"""python scripts/train_probe.py --frac 10 --feats /kaggle/working/ckpt/clip_feats.npy --ckpt-dir /kaggle/working/ckpt"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from src.probe import run_probe

p = argparse.ArgumentParser()
p.add_argument("--frac", type=int, choices=[10, 100], required=True)
p.add_argument("--feats", required=True)
p.add_argument("--ckpt-dir", default="checkpoints")
a = p.parse_args()
cfg = {**yaml.safe_load(open("configs/data.yaml")), **yaml.safe_load(open("configs/probe.yaml"))}
run_probe(cfg, a.frac, a.ckpt_dir, a.feats)
