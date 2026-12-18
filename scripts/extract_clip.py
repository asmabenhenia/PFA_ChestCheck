"""Pass EVERY image (train, val, test) through frozen BiomedCLIP once; save the 512-d features.
python scripts/extract_clip.py --out /kaggle/working/ckpt/clip_feats.npy
Heavy file (about 230 MB): never commit it."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from src.data import add_label_columns, clean_metadata, load_hf_dataset
from src.features import extract_clip_features
from src.models import load_biomedclip

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--batch-size", type=int, default=128)
a = p.parse_args()
cfg = yaml.safe_load(open("configs/data.yaml"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ds, df_raw = load_hf_dataset(cfg["dataset_id"], cfg["dataset_split"])
df, _ = clean_metadata(df_raw, cfg["max_valid_age"])
df = add_label_columns(df)
model, preprocess = load_biomedclip(device=device)
feats = extract_clip_features(model, preprocess, ds, df, a.out, device, a.batch_size)
print("features saved:", feats.shape, "->", a.out)  # expected (112120, 512)
