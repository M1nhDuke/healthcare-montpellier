"""Derive lesions from a segmentation mask (docs/adr/0002: no separate detector)."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

from minerva.pipeline.schema import Lesion, Volumes

# 26-connectivity: voxels touching by a corner belong to the same lesion.
_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def extract_lesions(
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    labels: dict[str, int],
    min_volume_ml: float = 0.0,
) -> tuple[list[Lesion], Volumes]:
    """Split the mask into connected lesions, largest first, and sum their volumes.

    Components smaller than ``min_volume_ml`` are treated as noise and dropped from both
    the lesion list and the total, so the total always equals the sum of reported lesions.
    """
    if mask.ndim != 3:
        raise ValueError(f"expected a 3D mask, got shape {mask.shape}")
    unknown = set(np.unique(mask).tolist()) - {0, *labels.values()}
    if unknown:
        raise ValueError(f"mask contains unknown labels {sorted(unknown)}")

    voxel_ml = math.prod(spacing_mm) / 1000.0
    components, _ = ndimage.label(mask > 0, structure=_CONNECTIVITY)
    found: list[tuple[Volumes, tuple, float]] = []

    for component_id, box in enumerate(ndimage.find_objects(components), start=1):
        region = components[box] == component_id
        values = mask[box][region]
        volumes = Volumes(
            necrosis_ml=float(np.count_nonzero(values == labels["necrosis"])) * voxel_ml,
            oedema_ml=float(np.count_nonzero(values == labels["oedema"])) * voxel_ml,
            enhancing_ml=float(np.count_nonzero(values == labels["enhancing"])) * voxel_ml,
        )
        if volumes.whole_tumour_ml < min_volume_ml:
            continue
        offset = np.array([s.start for s in box])
        points_mm = (np.argwhere(region) + offset) * np.asarray(spacing_mm)
        bbox = (tuple(int(s.start) for s in box), tuple(int(s.stop - 1) for s in box))
        found.append((volumes, bbox, max_diameter_mm(points_mm)))

    found.sort(key=lambda item: item[0].whole_tumour_ml, reverse=True)
    lesions = [
        Lesion(index=i, volumes=volumes, bbox_voxels=bbox, max_diameter_mm=diameter)
        for i, (volumes, bbox, diameter) in enumerate(found)
    ]
    total = Volumes(
        necrosis_ml=sum(lesion.volumes.necrosis_ml for lesion in lesions),
        oedema_ml=sum(lesion.volumes.oedema_ml for lesion in lesions),
        enhancing_ml=sum(lesion.volumes.enhancing_ml for lesion in lesions),
    )
    return lesions, total


def max_diameter_mm(points_mm: np.ndarray) -> float:
    """Largest distance between two voxel centres of a lesion (3D Feret diameter).

    Measured centre to centre, so a lesion one voxel wide has diameter 0.
    """
    if len(points_mm) < 2:
        return 0.0
    if len(points_mm) > 4:
        # The farthest pair always lies on the convex hull; "QJ" copes with flat lesions.
        points_mm = points_mm[ConvexHull(points_mm, qhull_options="QJ").vertices]
    return float(pdist(points_mm).max())
