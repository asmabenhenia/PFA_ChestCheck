# Project state (updated 2026-12-17)

- [x] Step 1 code: src/models.py (TXV DenseNet121 PadChest weights, BiomedCLIP)
- [ ] Step 1 check: run notebooks/01_load_models.ipynb on a GPU, confirm the 4 shapes (NOT confirmed yet)
- [ ] Step 1: fill the [to verify] items in docs/licenses.md
- [x] Step 2 done: pipeline ran, 7 tests passed, results/data committed (see HANDOFF)
- [x] Step 3 code written (not run): src/metrics.py, src/train.py, scripts/train.py, configs/train.yaml, tests/test_metrics.py, notebooks/03_train.ipynb
- [ ] Step 3 runs: resnet50_10 DONE (val AUROC 0.721). To do: txv_10, resnet50_100, txv_100
- [ ] Step 4: BiomedCLIP features + linear probe (10 and 100)
- [ ] Step 5: calibration, thresholds, test evaluation (once), bootstrap CI, Grad-CAM
- [ ] Step 6: Gradio app
