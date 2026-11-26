"""Load, crop to the brain, normalise and cache cases as arrays shared by every trained model.

The same ``prepare`` runs at training time (through the on-disk cache) and at inference
time (in memory), so models always see identically preprocessed inputs.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

from minerva.pipeline.schema import Inputs, Sequence

CHANNELS = (Sequence.T1N, Sequence.T1C, Sequence.T2W, Sequence.T2F)


@dataclass(frozen=True)
class CaseMeta:
    case_id: str
    original_shape: tuple[int, int, int]
    spacing_mm: tuple[float, float, float]
    affine: list[list[float]]
    # Brain bounding box in original voxels: [start, stop) per axis.
    brain_box: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    # Raw-intensity mean/std per channel inside the brain, before normalisation.
    raw_mean: tuple[float, ...]
    raw_std: tuple[float, ...]


@dataclass(frozen=True)
class PreparedCase:
    image: np.ndarray  # (C, X, Y, Z) float32, z-scored inside the brain, 0 outside
    mask: np.ndarray | None  # (X, Y, Z) int16 labels, same crop
    meta: CaseMeta


def load_inputs(inputs: Inputs) -> tuple[np.ndarray, nib.Nifti1Image]:
    images = [nib.load(inputs.sequences[s]) for s in CHANNELS]
    stacked = np.stack([np.asarray(i.dataobj, dtype=np.float32) for i in images])
    return stacked, images[0]


def prepare(
    case_id: str, image: np.ndarray, mask: np.ndarray | None, reference: nib.Nifti1Image
) -> PreparedCase:
    brain = np.any(image != 0, axis=0)
    if not brain.any():
        raise ValueError(f"{case_id}: image is empty")
    coords = np.argwhere(brain)
    start, stop = coords.min(axis=0), coords.max(axis=0) + 1
    box = tuple(slice(int(a), int(b)) for a, b in zip(start, stop, strict=True))
    cropped = image[(slice(None), *box)]
    brain_crop = brain[box]

    normalised = np.zeros_like(cropped)
    means, stds = [], []
    for c in range(cropped.shape[0]):
        values = cropped[c][brain_crop]
        mean, std = float(values.mean()), float(values.std()) or 1.0
        normalised[c][brain_crop] = (values - mean) / std
        means.append(mean)
        stds.append(std)

    meta = CaseMeta(
        case_id=case_id,
        original_shape=tuple(int(s) for s in image.shape[1:]),
        spacing_mm=tuple(float(z) for z in reference.header.get_zooms()[:3]),
        affine=reference.affine.tolist(),
        brain_box=tuple((int(a), int(b)) for a, b in zip(start, stop, strict=True)),
        raw_mean=tuple(means),
        raw_std=tuple(stds),
    )
    cropped_mask = None if mask is None else mask[box].astype(np.int16)
    return PreparedCase(normalised, cropped_mask, meta)


def uncrop(mask: np.ndarray, meta: CaseMeta) -> np.ndarray:
    """Paste a mask predicted on the brain crop back onto the original grid."""
    full = np.zeros(meta.original_shape, dtype=np.int16)
    full[tuple(slice(a, b) for a, b in meta.brain_box)] = mask
    return full


def crop_at(array: np.ndarray, centre: tuple[int, ...], size: tuple[int, ...]) -> np.ndarray:
    """Crop the last len(size) axes around ``centre``, zero-padding where the crop leaves the
    array."""
    spatial = array.shape[-len(size) :]
    out = np.zeros(array.shape[: -len(size)] + tuple(size), dtype=array.dtype)
    src, dst = [], []
    for c, s, n in zip(centre, size, spatial, strict=True):
        lo = int(c) - s // 2
        a, b = max(lo, 0), min(lo + s, n)
        src.append(slice(a, b))
        dst.append(slice(a - lo, b - lo))
    lead = (slice(None),) * (array.ndim - len(size))
    out[lead + tuple(dst)] = array[lead + tuple(src)]
    return out


class CaseCache:
    """Prepared cases stored as uncompressed float16 .npy files, memory-mapped on read."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _paths(self, case_id: str) -> tuple[Path, Path, Path]:
        base = self.root / case_id
        return base / "image.npy", base / "mask.npy", base / "meta.json"

    def get(self, case_id: str, inputs: Inputs, seg_path: Path | None) -> PreparedCase:
        image_path, mask_path, meta_path = self._paths(case_id)
        if not meta_path.exists():
            image, reference = load_inputs(inputs)
            mask = None if seg_path is None else np.rint(np.asarray(nib.load(seg_path).dataobj))
            prepared = prepare(case_id, image, mask, reference)
            image_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(image_path, prepared.image.astype(np.float16))
            if prepared.mask is not None:
                np.save(mask_path, prepared.mask)
            # Written last: its presence marks a complete cache entry.
            meta_path.write_text(json.dumps(asdict(prepared.meta)))
        meta = json.loads(meta_path.read_text())
        meta = CaseMeta(**{k: _tuples(v) if k != "affine" else v for k, v in meta.items()})
        return PreparedCase(
            np.load(image_path, mmap_mode="r"),
            np.load(mask_path, mmap_mode="r") if mask_path.exists() else None,
            meta,
        )


def _tuples(value):
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value
