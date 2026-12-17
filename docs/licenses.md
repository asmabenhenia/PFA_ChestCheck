# Licenses and sources of the pre-trained models

Last checked: 2026-12-17. Items marked **[to verify]** were not confirmed from a primary source and must be checked before the report.

## Summary

| Model | Role | Source | Code license | Weights chosen |
| --- | --- | --- | --- | --- |
| TorchXRayVision DenseNet121 | B: chest X-ray specialist | https://github.com/mlmed/torchxrayvision | Apache-2.0 | `densenet121-res224-pc` (PadChest) |
| BiomedCLIP | C: biomedical foundation model | https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 | MIT | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` |

## TorchXRayVision DenseNet121

- **Library and weights source:** https://github.com/mlmed/torchxrayvision. The weights are downloaded by the library from the project's GitHub release `v1`.
- **License:** the `LICENSE` file shipped with `torchxrayvision` 1.5.7 states that the main library, including `xrv.models`, is Apache-2.0, and that the separate `xrv.baseline_models` package has licenses that vary per model (not used here).
- **Training data of the weights.** The library's own descriptions and names:

| Weights | Trained on | Used? | Reason |
| --- | --- | --- | --- |
| `densenet121-res224-pc` | PadChest | **Yes** | No NIH data. Its labels include 14 NIH pathology names, close to the NIH label set |
| `densenet121-res224-chex` | CheXpert | Possible | No NIH data, but covers only 7 of the 14 NIH names |
| `densenet121-res224-mimic_nb`, `-mimic_ch` | MIMIC-CXR | Possible | No NIH data, covers the same 7 names |
| `densenet121-res224-nih` | NIH ChestX-ray14 | **No** | Saw NIH images (leakage) |
| `densenet121-res224-all` | nih, pc, chex, mimic_ch, google, openi, rsna | **No** | Includes NIH |
| `densenet121-res224-rsna` | RSNA pneumonia challenge | **No** | The challenge images are believed to come from NIH ChestX-ray14 **[to verify]** |

- **Preprocessing the model expects** (library README): one gray channel, `xrv.datasets.normalize(img, 255)` to bring 8-bit pixels to the range [-1024, 1024], center crop and resize to 224 by 224 with `XRayCenterCrop` and `XRayResizer(224)`.
- **Outputs:** 18 pathologies. For the single-dataset weights, only the pathologies that exist in that dataset are valid; the others predict randomly (library README). Only the new 14-output head is used in the project.
- **Terms of the training datasets** (PadChest, CheXpert, MIMIC-CXR): each dataset has its own terms of use. Look them up and record them here **[to verify]**.
- **Paper for the report:** Cohen et al., *TorchXRayVision: A library of chest X-ray datasets and models*, 2022 **[to verify the exact reference]**. The library source also cites https://arxiv.org/abs/2002.02497 for the `all` model.

## BiomedCLIP

- **Source:** https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
- **License:** MIT (model card).
- **Training data:** PMC-15M, 15 million figure and caption pairs from PubMed Central articles (model card). This is not a chest X-ray archive, and overlap with NIH images cannot be fully verified; it is reported as a limitation (spec section 5.5).
- **Intended use stated by the authors:** solely for future visual-language research and for reproducing the paper's results. The model card also says: "Any deployed use case of the model, commercial or otherwise, is currently out of scope." The model is English only.
- **Consequence for ChestCheck:** BiomedCLIP is used for the research comparison only. It cannot be the application model anyway (no standard Grad-CAM, spec section 7.3), so it is not deployed. If it were ever selected for the application, this restriction would have to be addressed first.
- **How it is loaded:** `open_clip.create_model_and_transforms('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')`. The model card suggests `open_clip_torch==2.23.0` and `transformers==4.35.2`; if the latest versions fail, try those.
- **Paper for the report:** Zhang et al., 2023, *BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen million scientific image-text pairs* **[to verify the exact reference]**.

## Data (attribution required by the specification)

- **NIH ChestX-ray14**, provided by the NIH Clinical Center. Official source: https://nihcc.app.box.com/v/ChestXray-NIHCC. The NIH Clinical Center must be credited as the data provider.
- **Hugging Face copy used:** `chehablab/NIHChestXR`, CC0-1.0 (dataset card). The images themselves are never committed to the repository.
