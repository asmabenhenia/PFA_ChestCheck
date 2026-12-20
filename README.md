# ChestCheck (PFA)

Research and learning tool: reads one frontal chest X-ray and estimates, for the 14 NIH ChestX-ray14 pathologies,
a calibrated probability, an uncertainty flag and a Grad-CAM heat map. **Not a medical device.**

Three models, each with 10% and 100% of the training labels, are compared on a patient-level split:
ResNet50 (ImageNet), TorchXRayVision DenseNet121 (PadChest weights, no NIH data) and a linear probe on frozen BiomedCLIP.
The application uses the selected model (TorchXRayVision DenseNet121).

## Layout
`src/` code (data, models, training, metrics, calibration, Grad-CAM, inference) | `scripts/` command-line entry points |
`configs/` YAML settings | `notebooks/` Colab/Kaggle notebooks that call `src/` | `tests/` pytest | `results/` small CSV/JSON results |
`docs/` licenses, state, figures | `app/` Gradio application. No images, data or large weights in Git.

## Install and run the tests
```
pip install -r requirements.txt     # on a PC also: pip install torch torchvision
python -m pytest -q
```

## Reproduce
1. `python scripts/build_data.py` (data pipeline, seed 42, writes `results/data/`)
2. `python scripts/train.py --model resnet50|txv --frac 10|100` and `scripts/extract_clip.py` + `scripts/train_probe.py` (GPU, see notebooks 03 and 04)
3. `python scripts/eval_val.py` (validation only), commit `results/eval/calibration.json`, then `scripts/predict_test.py` once (GPU) and `scripts/eval_test.py`
4. `python scripts/uncertainty.py`, `scripts/sex_ci.py`, `scripts/select_examples.py`, `scripts/gradcam.py`

## Run the application
```
pip install -r app/requirements.txt
python scripts/export_bundle.py --ckpt path/to/txv_100/best.pt     # creates app/model_bundle.pt
python app/app.py                                                  # open the printed local address
```
The bundle contains the weights, preprocessing recipe, temperature, per-pathology scaling, 14 thresholds, uncertainty band and pathology order.
To deploy on Hugging Face Spaces: create a Gradio Space, upload `app/` (with `model_bundle.pt`), `src/` and `app/requirements.txt` as `requirements.txt`.

## Licenses and data
See `docs/licenses.md`. Data: NIH ChestX-ray14 (NIH Clinical Center), Hugging Face copy `chehablab/NIHChestXR` (CC0). Uploaded images are not stored.
