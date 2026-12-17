"""python scripts/train.py --model resnet50 --frac 10 --ckpt-dir /kaggle/working/ckpt"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from src.train import run

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["resnet50", "txv"], required=True)
p.add_argument("--frac", type=int, choices=[10, 100], required=True)
p.add_argument("--ckpt-dir", default="checkpoints")  # on Colab: a Google Drive folder
a = p.parse_args()
cfg = {**yaml.safe_load(open("configs/data.yaml")), **yaml.safe_load(open("configs/train.yaml"))}
run(cfg, a.model, a.frac, a.ckpt_dir)
