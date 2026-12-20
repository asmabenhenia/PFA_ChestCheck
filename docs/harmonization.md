# Pathology name harmonization (spec step 2)

One order for all three models: slot k of every label vector, every model output, every threshold and the app table is `PATHOLOGIES[k]` in `src/data.py`.
The dataset class ID is slot + 1 (ID 0 = "No Finding", not an output; derived when all 14 slots are 0).
The final layer of ResNet50 and TorchXRayVision is replaced by a fresh 14-output layer trained in this order, so the original output order of TorchXRayVision (18 pathologies) is never used.

| Slot | Dataset ID | Name used in the project | TorchXRayVision name (from memory, verify) | Note |
|---|---|---|---|---|
| 0 | 1 | Atelectasis | Atelectasis | |
| 1 | 2 | Cardiomegaly | Cardiomegaly | |
| 2 | 3 | Effusion | Effusion | |
| 3 | 4 | Infiltration | Infiltration | NIH-specific, vague category |
| 4 | 5 | Mass | Mass | |
| 5 | 6 | Nodule | Nodule | |
| 6 | 7 | Pneumonia | Pneumonia | |
| 7 | 8 | Pneumothorax | Pneumothorax | |
| 8 | 9 | Consolidation | Consolidation | |
| 9 | 10 | Edema | Edema | |
| 10 | 11 | Emphysema | Emphysema | |
| 11 | 12 | Fibrosis | Fibrosis | |
| 12 | 13 | Pleural Thickening | Pleural_Thickening | underscore in the library; `normalize_name` treats both the same |
| 13 | 14 | Hernia | Hernia | |

TorchXRayVision also has pathologies absent from NIH (for example Lung Lesion, Lung Opacity, Fracture, Enlarged Cardiomediastinum): ignored.
To verify the names on your machine: `python -c "import torchxrayvision as xrv; print(xrv.datasets.default_pathologies)"`.
Tested by `tests/test_data.py` (label conversion, names with spaces or underscores).
