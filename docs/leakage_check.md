# Data leakage check (spec 5.5), text for the report

**Question.** Did any model see NIH ChestX-ray14 test images before the evaluation?

**Patient-level split.** All images of a patient are in one split only (train, validation or test), with a fixed seed (42);
`tests/test_data.py::test_no_patient_overlap` checks that the three patient sets are disjoint. The test set was predicted once,
after the final model, thresholds and calibration were frozen and committed.

**TorchXRayVision weights.** The library publishes several DenseNet121 weight sets. From the library's own descriptions:

| Weights | Trained on | Used |
|---|---|---|
| densenet121-res224-all | NIH, PadChest, CheXpert, MIMIC-CXR and others | No (contains NIH) |
| densenet121-res224-nih | NIH ChestX-ray14 | No (NIH) |
| densenet121-res224-rsna | RSNA pneumonia challenge, images believed to come from NIH ChestX-ray14 (to verify) | No (precaution) |
| densenet121-res224-chex | CheXpert | Allowed, not used |
| densenet121-res224-mimic_nb / mimic_ch | MIMIC-CXR | Allowed, not used |
| **densenet121-res224-pc** | **PadChest** | **Yes** |

`src/models.py` raises an error if an excluded weight set is requested.
PadChest was chosen because its label set contains the NIH pathology names, so the backbone features are relevant, without NIH images.

**ResNet50.** ImageNet weights (photographs): no chest X-rays.

**BiomedCLIP.** Pre-trained on PMC-15M (figures and captions from PubMed Central). Overlap with NIH ChestX-ray14 images
cannot be fully verified: this is reported as a limitation, not solved.

**Sanity check.** Validation and test scores agree (txv_100: 0.8014 vs 0.8022 mean AUROC), and TorchXRayVision at 10% (0.759) is far
from its 100% score (0.802): no sign of the leakage red flags listed in the project guide.

**Items to verify before submission:** RSNA origin of images; exact training sets of the `pc` weights (library documentation).
