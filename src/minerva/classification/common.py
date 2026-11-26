"""Shared pieces for the tumour-type classifiers: classes, mask sources, prediction files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Protocol

import nibabel as nib
import numpy as np
from scipy import ndimage

from minerva.data.volumes import PreparedCase
from minerva.pipeline.schema import Classification, Inputs, TumourType

CLASSES = [t.value for t in TumourType]  # fixed column order for every model


class Classifier(Protocol):
    def __call__(self, case_id: str, inputs: Inputs, mask_path: Path) -> Classification: ...


def mask_for(case: PreparedCase, mask_dir: Path | None) -> np.ndarray:
    """Ground-truth mask from the cache, or a segmenter's prediction cropped to the same box.

    Evaluating on ground truth isolates the classifier; on predictions it measures the
    pipeline end to end.
    """
    if mask_dir is None:
        if case.mask is None:
            raise ValueError(f"{case.meta.case_id}: no ground-truth mask cached")
        return np.asarray(case.mask)
    full = np.rint(np.asarray(nib.load(mask_dir / f"{case.meta.case_id}.nii.gz").dataobj))
    return full[tuple(slice(a, b) for a, b in case.meta.brain_box)].astype(np.int16)


def largest_lesion_centre(mask: np.ndarray) -> tuple[int, int, int]:
    """Centre of the bounding box of the largest connected tumour component (image centre if
    the mask is empty)."""
    components, n = ndimage.label(mask > 0, structure=np.ones((3, 3, 3)))
    if n == 0:
        return tuple(s // 2 for s in mask.shape)
    sizes = ndimage.sum_labels(np.ones_like(components), components, index=range(1, n + 1))
    box = ndimage.find_objects(components)[int(np.argmax(sizes))]
    return tuple((s.start + s.stop - 1) // 2 for s in box)


def write_predictions(path: Path, ids: list[str], probabilities: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", *(f"p_{c}" for c in CLASSES)])
        for case_id, row in zip(ids, probabilities, strict=True):
            writer.writerow([case_id, *(f"{p:.6f}" for p in row)])


def read_predictions(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    probabilities = np.array([[float(r[f"p_{c}"]) for c in CLASSES] for r in rows])
    return [r["case_id"] for r in rows], probabilities


def to_classification(probabilities: np.ndarray, provenance) -> Classification:
    p = np.clip(np.asarray(probabilities, dtype=float), 0, 1)
    p = p / p.sum()
    return Classification(
        provenance=provenance,
        probabilities={TumourType(c): float(v) for c, v in zip(CLASSES, p, strict=True)},
    )
