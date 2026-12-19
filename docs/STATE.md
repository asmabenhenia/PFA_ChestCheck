# Project state (updated 2026-12-19)

- [x] Step 1 code; BiomedCLIP and TXV load (all 6 runs worked). [ ] licenses.md `[to verify]`, 1-page literature review
- [x] Step 2 data pipeline (executed). [ ] name-harmonization table, leakage-check text for the report
- [x] Step 3: all 6 configurations trained (validation mean AUROC: resnet50 10%=0.721, 100%=0.799; txv 10%=0.762, 100%=0.801; clip probe 10%=0.753, 100%=0.780)
- [x] Step 4 code written (not run): scripts/eval_val.py, predict_test.py, eval_test.py, benchmark.py, src/calibration.py
- [x] A. eval_val.py run: ECE ~0.27-0.34 before AND after temperature (T about 0.85-1.13): one T cannot undo the shift from the weighted loss. Added per-pathology scaling (fit_platt). Re-run eval_val.py, then choose final model (proposal: txv_100) and commit results/eval/calibration.json
- [ ] B. predict_test.py on Kaggle ONCE, then eval_test.py locally
- [ ] Grad-CAM + error analysis on the selected model, benchmark.py
- [ ] Gradio app, README, report, slides
