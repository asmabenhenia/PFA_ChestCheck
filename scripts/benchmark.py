"""Cost metrics (spec 7.2): parameters, size, latency for 1 image and throughput for a batch. GPU.
python scripts/benchmark.py"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
import yaml

from src.models import count_parameters, load_biomedclip
from src.train import build_model

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = yaml.safe_load(open("configs/train.yaml"))["txv_weights"]


def bench(model, shape, name, extra_params=0):
    model = model.to(dev).eval(); res = {"model": name}
    res["parameters"] = count_parameters(model)[0] + extra_params
    res["size_mb_fp32"] = round(res["parameters"] * 4 / 1e6, 1)
    with torch.no_grad():
        for b, key in ((1, "ms_per_image_batch1"), (32, "images_per_s_batch32")):
            x = torch.randn(b, *shape, device=dev)
            for _ in range(10): model(x)
            if dev.type == "cuda": torch.cuda.synchronize()
            t = time.perf_counter(); n = 50
            for _ in range(n): model(x)
            if dev.type == "cuda": torch.cuda.synchronize()
            dt = (time.perf_counter() - t) / n
            res[key] = round(dt * 1000, 2) if b == 1 else round(b / dt, 1)
    res["device"] = str(dev); return res


rows = [bench(build_model("resnet50", weights), (3, 224, 224), "resnet50"),
        bench(build_model("txv", weights), (1, 224, 224), "txv_densenet121")]
clip, _ = load_biomedclip(device=dev)
enc = clip.visual  # image encoder (the probe adds only 7,182 parameters)
rows.append(bench(enc, (3, 224, 224), "biomedclip_image_encoder+probe", extra_params=7182))
df = pd.DataFrame(rows); Path("results/eval").mkdir(parents=True, exist_ok=True)
df.to_csv("results/eval/benchmark.csv", index=False); print(df.to_string(index=False))
