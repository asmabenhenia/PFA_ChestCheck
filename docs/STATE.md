# Project state (updated 2026-12-17)

- [x] Step 1 code: src/models.py loads TXV DenseNet121 (PadChest weights) and BiomedCLIP
- [ ] Step 1 check: run notebooks/01_load_models.ipynb on a GPU, confirm the 4 shapes
- [ ] Step 1: fill the [to verify] items in docs/licenses.md (PadChest, CheXpert, MIMIC terms, papers)
- [x] Step 2 code: data pipeline (src/data.py, scripts/build_data.py, tests/test_data.py)
- [ ] Step 2 check: run notebooks/02_data_pipeline.ipynb, commit results/data
- [ ] Step 3: training (ResNet50, TXV fine-tuning), metrics, early stopping
- [ ] Step 4: BiomedCLIP features + linear probe
- [ ] Step 5: calibration, thresholds, Grad-CAM, bootstrap CI
- [ ] Step 6: Gradio app
