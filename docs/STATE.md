# Project state (updated 2026-12-19)

- [x] Steps 1-3: models load, data pipeline, 6 configurations trained
- [x] Final model chosen on validation: txv_100 (frozen BEFORE looking at test)
- [x] Calibration (temperature + per-pathology scaling), Youden thresholds: results/eval/calibration.json
- [x] Test predictions made once; test evaluation done (results/eval/test_*.csv, docs/figures)
- [ ] scripts/sex_ci.py (sensitivity/specificity by sex with intervals)
- [ ] scripts/select_examples.py then notebooks/06_gradcam.ipynb (Grad-CAM, error analysis)
- [ ] scripts/uncertainty.py (band set on validation); scripts/benchmark.py (cost metrics)
- [ ] Gradio app, README, report, slides; licenses.md [to verify], literature review, name-harmonization table, leakage-check text
