# 0001 — Train and benchmark on BraTS 2023 (glioma, meningioma, metastasis)

**Status:** Accepted

## Context
We need 3D multi-sequence MRI with segmentation labels, plus a tumour-type label for classification, from one consistent source.

## Decision
- Use the BraTS 2023 adult glioma, meningioma and metastasis subsets. The subset a case comes from gives its tumour-type label.
- Split by patient into train/val/test and freeze the split at M0. The test split is only used for final benchmarks and demo cases.
- Data never enters git. Each member downloads it with their own Synapse credentials through a script in `scripts/`.

## Consequences
- Each subset comes from different hospitals and protocols, so a classifier could learn the site instead of the tumour. See [0002](0002-segmentation-centric-stages.md) for the mitigation.
- Verify at M0 that preprocessing (SRI24 space, 1 mm, skull stripping) and label conventions are the same across the three subsets.
- Check the BraTS data-use terms before publishing any trained weights or derived outputs.
