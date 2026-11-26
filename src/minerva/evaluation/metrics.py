"""Segmentation and classification metrics for the benchmark tables."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# BraTS evaluation regions, as sets of label names.
REGIONS = {
    "WT": ("necrosis", "oedema", "enhancing"),  # whole tumour
    "TC": ("necrosis", "enhancing"),  # tumour core
    "ET": ("enhancing",),  # enhancing tumour
}
# BraTS convention: HD95 when exactly one of prediction / ground truth is empty.
HD95_EMPTY_PENALTY_MM = 373.13


def region_mask(mask: np.ndarray, region: str, labels: dict[str, int]) -> np.ndarray:
    return np.isin(mask, [labels[name] for name in REGIONS[region]])


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    total = pred.sum() + gt.sum()
    if total == 0:
        return 1.0  # both empty: perfect agreement
    return float(2 * np.logical_and(pred, gt).sum() / total)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, structure=np.ones((3, 3, 3)), border_value=0)


def hd95(pred: np.ndarray, gt: np.ndarray, spacing_mm: tuple[float, ...]) -> float:
    """95th-percentile symmetric Hausdorff distance between surfaces, in mm."""
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return HD95_EMPTY_PENALTY_MM
    pred_surface, gt_surface = _surface(pred), _surface(gt)
    to_gt = ndimage.distance_transform_edt(~gt_surface, sampling=spacing_mm)
    to_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing_mm)
    return float(
        max(np.percentile(to_gt[pred_surface], 95), np.percentile(to_pred[gt_surface], 95))
    )


def segmentation_scores(
    pred: np.ndarray, gt: np.ndarray, spacing_mm: tuple[float, ...], labels: dict[str, int]
) -> dict[str, float]:
    scores = {}
    for region in REGIONS:
        p, g = region_mask(pred, region, labels), region_mask(gt, region, labels)
        scores[f"dice_{region}"] = dice(p, g)
        scores[f"hd95_{region}"] = hd95(p, g, spacing_mm)
    return scores


def classification_scores(
    y_true: list[str], probabilities: np.ndarray, classes: list[str]
) -> dict[str, object]:
    """Accuracy, balanced accuracy, macro F1, per-class recall, confusion matrix, log loss."""
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        log_loss,
        recall_score,
    )

    y_pred = [classes[i] for i in np.argmax(probabilities, axis=1)]
    recalls = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "log_loss": log_loss(y_true, probabilities, labels=classes),
        **{f"recall_{c}": float(r) for c, r in zip(classes, recalls, strict=True)},
        "confusion": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }
