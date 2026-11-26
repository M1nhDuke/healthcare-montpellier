"""Build the configured segmenter and classifier; heavy imports happen only for the one chosen."""

from __future__ import annotations

import warnings
from pathlib import Path

from minerva.pipeline.run import Classifier, Segmenter


def build_segmenter(seg_cfg: dict, profile: dict, name: str | None = None) -> Segmenter:
    name = name or seg_cfg["production"]
    if name == "nnunet":
        from minerva.segmentation.nnunet import NnUNetSegmenter

        nn = seg_cfg["nnunet"]
        return NnUNetSegmenter(
            nn["dataset_id"],
            nn["configuration"],
            profile["nnunet"]["folds"],
            profile["nnunet"]["trainer"],
        )
    if name == "segresnet":
        from minerva.segmentation.segresnet import SegResNetSegmenter

        return SegResNetSegmenter(
            Path(seg_cfg["segresnet"]["checkpoint"]), profile["device"], profile["amp"]
        )
    raise ValueError(f"unknown segmenter {name!r}")


def build_classifier(
    cls_cfg: dict, profile: dict, labels: dict[str, int], name: str | None = None
) -> Classifier | None:
    """The configured classifier, or None (with a warning) if it is not trained yet."""
    name = name or cls_cfg["production"]
    if name == "none":
        return None
    if name == "cnn":
        checkpoint = Path(cls_cfg["cnn"]["checkpoint"])
        if not checkpoint.exists():
            warnings.warn(f"{checkpoint} not found; reports will omit tumour type", stacklevel=2)
            return None
        from minerva.classification.cnn import CnnClassifier

        return CnnClassifier(checkpoint, profile["device"], profile["amp"])
    if name == "radiomics":
        run_dir = Path(cls_cfg["radiomics"]["run_dir"])
        if not (run_dir / "model.json").exists():
            warnings.warn(f"{run_dir} has no model; reports will omit tumour type", stacklevel=2)
            return None
        from minerva.classification.radiomics import RadiomicsClassifier

        return RadiomicsClassifier(run_dir, labels)
    raise ValueError(f"unknown classifier {name!r}")
