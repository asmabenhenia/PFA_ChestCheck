# ChestCheck: comparing three pre-trained approaches for chest X-ray classification with few labels (DRAFT)

*Draft generated from the project results. Items marked [verify] must be checked against the original sources before submission. Numbers come from `results/eval/*.csv`.*

## 1. Introduction
Reading a chest X-ray requires a radiologist, and labeled images are expensive. We ask: does a model that already knows chest X-rays
(TorchXRayVision DenseNet121) or a large biomedical foundation model (BiomedCLIP) beat an ordinary ImageNet network (ResNet50),
and does this advantage shrink when all training labels are used instead of 10%? We also ask whether the probabilities can be trusted
and where the selected model looks. ChestCheck is a research and learning tool, not a medical device.

## 2. Related work (to expand, one page) [verify every reference]
- NIH ChestX-ray14 dataset: Wang et al., CVPR 2017. Labels extracted from reports by text mining.
- CheXNet, a DenseNet121 on ChestX-ray14: Rajpurkar et al., 2017.
- TorchXRayVision: Cohen et al., 2022. BiomedCLIP: Zhang et al., 2023 (PMC-15M). CLIP: Radford et al., 2021.
- ResNet (He et al., 2016), DenseNet (Huang et al., 2017), Grad-CAM (Selvaraju et al., 2017).
- Calibration of neural networks and temperature scaling: Guo et al., 2017.
- Dataset problems and shortcuts: Oakden-Rayner, 2020 (hidden stratification, chest drains in pneumothorax); Zech et al., 2018 (confounders in pneumonia models).

## 3. Data
NIH ChestX-ray14, Hugging Face copy `chehablab/NIHChestXR` (CC0, 224x224): 112,120 frontal images, 30,805 patients, 14 pathologies, multi-label.
Cleaning: no missing values or duplicates; 16 impossible ages flagged (age is never a model input). "No Finding" is derived, not predicted.
The split is by patient (seed 42): 19,715 / 4,929 / 6,161 patients and 72,091 / 17,616 / 22,413 images (train / validation / test).
The official NIH test list could not be rebuilt from the Hugging Face columns, so the fallback of the specification was used.
The 10% condition is a fixed random 10% of the training patients: 1,972 patients, 6,758 images. Validation and test are identical in all configurations.
Five pathologies were fixed before any training from training prevalence (at least 2%): Effusion, Infiltration, Atelectasis, Cardiomegaly, Pneumothorax.
See `docs/harmonization.md` and `docs/leakage_check.md`.

## 4. Methods
**Models.** A: ResNet50 (timm, ImageNet), new 14-output layer, full fine-tuning. B: TorchXRayVision DenseNet121 with PadChest weights (no NIH data), new 14-output layer, full fine-tuning.
C: BiomedCLIP image encoder frozen, 512-d embeddings extracted once, linear probe (7,182 parameters).
**Training.** Same protocol for all: weighted binary cross-entropy (w = negatives / positives from the training rows used), Adam (lr 1e-4, probe 1e-3), batch 32, early stopping on validation mean AUROC (patience 3, probe 10), seed 42, one run per configuration.
Preprocessing is one function per model, shared by training and the application.
**Evaluation.** The test set was predicted once after freezing. Mean and per-pathology AUROC with 95% intervals from 1,000 patient-level bootstrap resamples; paired differences use the same resamples.
Thresholds per pathology maximize Youden's index on validation. Calibration: temperature scaling (spec) and per-pathology scaling sigmoid(a z + b) (extension), both fitted on validation.
Uncertainty band: a decision is uncertain if the raw logit is within 0.5 of the threshold (set on validation, 22.6% of decisions).
Grad-CAM on the last convolutional stage (7x7) of the selected DenseNet, on 8 randomly drawn test cases.

## 5. Results
**Table 1. Test mean AUROC (95% CI).**

| Configuration | 10% labels | 100% labels |
|---|---|---|
| ResNet50 | 0.712 (0.701-0.721) | 0.796 (0.788-0.804) |
| TorchXRayVision DenseNet121 | 0.759 (0.748-0.767) | **0.802 (0.794-0.810)** |
| BiomedCLIP linear probe | 0.751 (0.741-0.763) | 0.779 (0.772-0.787) |

Gain from 10% to 100%: ResNet50 +0.085, DenseNet +0.044, probe +0.028 (all intervals exclude zero). At 100%, DenseNet and ResNet50 are statistically tied (difference 0.006, interval -0.001 to 0.013);
at 10% DenseNet beats ResNet50 (+0.047) but not BiomedCLIP (+0.007, interval -0.006 to 0.018). Validation and test agree (DenseNet 100%: 0.801 vs 0.802).
The selected model (TorchXRayVision DenseNet121, 100%) was chosen on validation, before the test, for its validation score, its size (28 MB vs 94 MB for ResNet50) and Grad-CAM compatibility; BiomedCLIP cannot be the application model (frozen ViT, no standard Grad-CAM).

**Per pathology (selected model, test AUROC).** Best: Hernia 0.905 (very wide interval 0.815-0.965, few positives), Cardiomegaly 0.898, Edema 0.875, Effusion 0.868. Worst: Infiltration 0.697, Nodule 0.699, Pneumonia 0.723.

**Calibration.** Mean ECE (test) is 0.27-0.34 for all raw models; temperature scaling barely changes it (T between 0.85 and 1.13) because the weighted loss shifts probabilities upward, which one scalar cannot undo. Per-pathology scaling brings it to 0.004-0.005. Reliability curves are noisy in sparse high-probability bins.

**Thresholded performance (selected model, test).**

| Pathology | Sensitivity | Specificity | Precision |
|---|---|---|---|
| Effusion | 0.837 | 0.752 | 0.320 |
| Infiltration | 0.614 | 0.673 | 0.288 |
| Atelectasis | 0.724 | 0.689 | 0.213 |
| Cardiomegaly | 0.786 | 0.842 | 0.117 |
| Pneumothorax | 0.780 | 0.739 | 0.124 |

Macro-F1 over the 14 pathologies is 0.192. Precision is low for rare pathologies: with Youden thresholds, about 9 of 10 alerts for Cardiomegaly or Pneumothorax are false.

**By sex.** Mean AUROC 0.800 (men) vs 0.805 (women). The only difference excluding zero is Infiltration specificity (women -0.051, interval -0.090 to -0.013); with 10 comparisons this is weak evidence. Cardiomegaly sensitivity differs by 0.105 (interval -0.001 to 0.217).

**Grad-CAM.** Correct effusion and cardiomegaly cases show activation on the lower thorax and the cardiac silhouette. Several errors activate image borders, corner markers, the neck region and devices (tubes), compatible with shortcut learning, especially for pneumothorax. Eight cases and a 7x7 grid: qualitative only.

**Cost (to fill after `scripts/benchmark.py`).** Parameters, size, latency per image and throughput: TBD.

## 6. Discussion and limitations
Pre-training on chest X-rays helps most when labels are scarce, but with all labels a generic ImageNet network catches up. The frozen foundation model is cheap and gains little from more labels.
Limitations: text-mined and noisy labels; 224-pixel images hide small lesions; one hospital; frontal views only; one seed per configuration (intervals do not cover training randomness);
validation not reduced in the 10% condition; unverifiable overlap between BiomedCLIP pre-training and NIH; per-pathology scaling is fitted on validation (its test ECE is the honest value);
low precision for rare pathologies; the uncertainty band measures closeness to a threshold, not novelty: a color photograph received confident-looking probabilities (a color warning is shown, but a grayscale non-X-ray would pass);
Grad-CAM does not prove clinically valid reasoning. This is a research and learning tool, not a medical device.

## 7. Perspectives
LoRA fine-tuning of BiomedCLIP; multimodal models using age and sex; multiple seeds and the official NIH split; higher resolution; out-of-distribution detection; export (ONNX, quantization), REST API, container and CI.

## 8. Reproducibility and application
Code, configs, tests and small result files are in the GitHub repository (no images or data). Gradio application with input validation (empty, unreadable, wrong format, too large, too small, color warning),
calibrated probabilities, uncertainty flag, Grad-CAM and a disclaimer on every result. Images are not stored.
