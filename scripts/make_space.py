"""Assemble a folder ready to upload to a Hugging Face Space (Gradio).
python scripts/make_space.py            -> creates hf_space/ (needs app/model_bundle.pt, see export_bundle.py)
Then on huggingface.co: New Space > Gradio > upload the CONTENT of hf_space/ (the web upload handles the 28 MB file)."""
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "hf_space"
bundle = root / "app" / "model_bundle.pt"
if not bundle.exists():
    sys.exit("app/model_bundle.pt is missing: run scripts/export_bundle.py first.")
if out.exists():
    shutil.rmtree(out)
(out / "src").mkdir(parents=True)
shutil.copy(root / "app" / "app.py", out / "app.py")
shutil.copy(bundle, out / "model_bundle.pt")
for f in ("__init__", "gradcam", "inference", "preprocessing", "validation"):
    shutil.copy(root / "src" / f"{f}.py", out / "src" / f"{f}.py")
try:
    import gradio
    ver = gradio.__version__
except ImportError:
    ver = "5.0.0"  # replace with the Gradio version you tested locally
(out / "requirements.txt").write_text("torch\ntorchxrayvision\nnumpy\npandas\npillow\nmatplotlib\n")
(out / "README.md").write_text(f"""---
title: ChestCheck
emoji: 🩻
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: {ver}
app_file: app.py
pinned: false
---

# ChestCheck

Research and learning tool: estimates 14 chest X-ray findings (NIH ChestX-ray14) with calibrated probabilities,
an uncertainty flag and a Grad-CAM heat map. **Not a medical device; it does not replace a healthcare professional.**
Uploaded images are not stored. Model: TorchXRayVision DenseNet121 (PadChest weights, no NIH data) fine-tuned on NIH ChestX-ray14.
Code and report: https://github.com/asmabenhenia/PFA_ChestCheck
""", encoding="utf-8")
print("Ready:", out, "- gradio version written:", ver)
