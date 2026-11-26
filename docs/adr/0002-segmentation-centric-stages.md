# 0002 — Segmentation is the core model; detection comes from the mask

**Status:** Accepted

## Context
With 3D volumes and voxel masks, a separate detection network would duplicate what segmentation already gives us.

## Decision
- **Segmentation:** nnU-Net v2 `3d_fullres` in production, using the 5-fold ensemble. MONAI SegResNet is trained for comparison.
- **Detection:** lesion count, bounding boxes and multifocality come from the mask's connected components. No detector is trained.
- **Classification:** a 3D CNN on a tumour-centred crop (main model) and pyradiomics features from the predicted mask with XGBoost (baseline).
- **Shortcut check:** train a probe on non-tumour brain tissue only. If it can predict tumour type, the models are using site cues, and the write-up must report it.
- **Localisation:** map one lobe atlas into SRI24 once. Report hemisphere, lobe(s) with percentage overlap, midline crossing and ventricular contact. Midline shift and mass effect are stretch goals.
- **Explainability:** the variance across the 5 folds gives a segmentation uncertainty map, Grad-CAM explains the CNN, and SHAP explains the radiomics model. Confidence below a threshold makes the report hedge and add *« relecture recommandée »*.

## Amendment (M2)
- The radiomics baseline uses hand-crafted features (`src/minerva/classification/features.py`) instead of pyradiomics: lesion volumes and composition, shape, position, depth below the brain surface, and intensity percentiles per sub-region and sequence. pyradiomics often has no installable build on Windows with recent Python, and a small named feature set is easier to explain with SHAP in M3.
- The shortcut probe is an XGBoost model on *site features*: intensity statistics of brain tissue more than 10 mm from the tumour, raw scanner intensity levels and brain extent. If its balanced accuracy on val is well above chance (> 0.43), the write-up must report a shortcut risk.
- Training settings live in hardware profiles (`configs/laptop.yaml`, `configs/hpc.yaml`). The laptop profile (8 GB GPU) uses nnU-Net's 100-epoch trainer on fold 0, smaller patches, and a stratified subset of 300 train cases.

## Consequences
- Only two networks need training, and every stage can still be benchmarked on its own.
- A multi-task network (shared encoder with segmentation and classification heads) remains an optional experiment for the write-up.
