"""ChestCheck Gradio app. Run:  python app/app.py   (needs app/model_bundle.pt)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr
import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.gradcam import gradcam_map
from src.inference import DISCLAIMER, decide, load_bundle
from src.preprocessing import txv_transform
from src.validation import validate_file

# Loaded ONCE at start (F6), with its preprocessing and calibration.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL, BUNDLE = load_bundle(Path(__file__).with_name("model_bundle.pt"), DEVICE)
TF = txv_transform()
NAMES = BUNDLE["pathologies"]
NOTE = ("A flag can appear at a low probability: most pathologies are rare, and the thresholds balance missed "
        "cases against false alarms. Heat map: where the model looked, not proof of why.")


def analyze(file_path, pathology):
    path = file_path if isinstance(file_path, str) or file_path is None else getattr(file_path, "name", None)
    img, errors, warnings = validate_file(path)
    if errors:
        return pd.DataFrame(columns=["Pathology", "Probability (%)", "Status"]), "**Error:** " + " ".join(errors), None, None
    x = TF(img.resize((224, 224))).unsqueeze(0).to(DEVICE)
    cam, logits = gradcam_map(MODEL, x, NAMES.index(pathology))
    rows = decide(logits[0].cpu().numpy(), BUNDLE)
    flagged = [r[0] for r in rows if r[2] == "flagged"]
    unsure = [r[0] for r in rows if r[2].startswith("uncertain")]
    if flagged:
        msg = ["**Flagged:** " + ", ".join(flagged)]
    elif unsure:
        msg = ["**Nothing flagged with confidence.** Some findings are uncertain (below): this is NOT a 'No Finding' result."]
    else:
        msg = ["**No Finding** (no pathology flagged)."]
    if unsure:
        msg.append("**Uncertain, medical opinion needed:** " + ", ".join(unsure))
    msg += ["**Warning:** " + w for w in warnings] + [NOTE, "*" + DISCLAIMER + "*"]
    base = np.asarray(img.resize((224, 224)).convert("RGB"), dtype=np.float32) / 255
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    overlay = Image.fromarray((np.clip(0.6 * base + 0.4 * heat, 0, 1) * 255).astype(np.uint8))
    return pd.DataFrame(rows, columns=["Pathology", "Probability (%)", "Status"]), "\n\n".join(msg), overlay, img


try:
    demo = gr.Blocks(title="ChestCheck", delete_cache=(60, 60))  # uploaded files are not kept
except TypeError:
    demo = gr.Blocks(title="ChestCheck")
with demo:
    gr.Markdown("# ChestCheck\nUpload a frontal chest X-ray (JPG or PNG). " + DISCLAIMER)
    with gr.Row():
        with gr.Column():
            inp = gr.File(label="Chest X-ray (JPG or PNG)", file_count="single", type="filepath")  # raw file: every check of validate_file applies
            sel = gr.Dropdown(NAMES, value="Effusion", label="Heat map for this pathology")
            btn = gr.Button("Analyze")
            preview = gr.Image(label="Image as analyzed", interactive=False)
        with gr.Column():
            msg = gr.Markdown()
            out_img = gr.Image(label="Grad-CAM heat map")
    table = gr.Dataframe(label="Calibrated probabilities", interactive=False)
    btn.click(analyze, [inp, sel], [table, msg, out_img, preview])

if __name__ == "__main__":
    demo.launch()
