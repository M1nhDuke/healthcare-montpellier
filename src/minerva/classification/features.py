"""Hand-crafted radiomics-style features for the XGBoost baseline and the site-shortcut probe.

``tumour_features`` describe the lesion (size, composition, shape, position, intensities).
``site_features`` deliberately ignore the tumour: if they predict tumour type, the models can
be learning which hospital a scan came from rather than the tumour (docs/adr/0002).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, stats

from minerva.data.volumes import CHANNELS, PreparedCase
from minerva.detection.lesions import extract_lesions

SUBREGION_NAMES = ("enhancing", "necrosis", "oedema")
PERCENTILES = (10, 50, 90)
SITE_PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
SITE_MARGIN_MM = 10.0  # tissue this close to the tumour is excluded from site features


def tumour_features(case: PreparedCase, mask: np.ndarray, labels: dict[str, int]) -> dict:
    spacing = case.meta.spacing_mm
    lesions, total = extract_lesions(mask, spacing, labels)
    wt = total.whole_tumour_ml
    f: dict[str, float] = {
        "n_lesions": len(lesions),
        "wt_ml": wt,
        "tc_ml": total.tumour_core_ml,
        "et_ml": total.enhancing_ml,
        "ncr_ml": total.necrosis_ml,
        "ed_ml": total.oedema_ml,
        "et_frac": total.enhancing_ml / wt if wt else math.nan,
        "ncr_frac": total.necrosis_ml / wt if wt else math.nan,
        "ed_frac": total.oedema_ml / wt if wt else math.nan,
        "ncr_over_tc": total.necrosis_ml / total.tumour_core_ml
        if total.tumour_core_ml
        else math.nan,
    }
    if lesions:
        largest = lesions[0]
        d = largest.max_diameter_mm
        f["largest_frac"] = largest.volumes.whole_tumour_ml / wt
        f["largest_diameter_mm"] = d
        # Volume relative to the sphere of the same diameter: 1 for a ball, small for elongated.
        sphere_ml = math.pi / 6 * d**3 / 1000
        f["largest_compactness"] = largest.volumes.whole_tumour_ml / sphere_ml if d else math.nan

    tumour = mask > 0
    brain = case.image[0] != 0
    if tumour.any():
        centroid = np.argwhere(tumour).mean(axis=0) + [a for a, _ in case.meta.brain_box]
        rel = centroid / np.asarray(case.meta.original_shape)
        f["centroid_lateral"] = abs(rel[0] - 0.5)  # distance from the midline, either side
        f["centroid_ap"], f["centroid_si"] = rel[1], rel[2]
        # Depth below the brain surface: extra-axial tumours (meningiomas) sit near zero.
        # Pad so the tight brain crop has background on every side.
        padded = np.pad(brain | tumour, 1)
        depth = ndimage.distance_transform_edt(padded, sampling=spacing)[1:-1, 1:-1, 1:-1]
        f["depth_mean_mm"] = float(depth[tumour].mean())
        f["depth_min_mm"] = float(depth[tumour].min())

    for c, sequence in enumerate(CHANNELS):
        channel = np.asarray(case.image[c], dtype=np.float32)
        for name in SUBREGION_NAMES:
            values = channel[mask == labels[name]]
            key = f"{sequence.value}_{name}"
            if values.size == 0:
                continue  # missing features stay NaN; XGBoost handles them natively
            f[f"{key}_mean"], f[f"{key}_std"] = float(values.mean()), float(values.std())
            for p, v in zip(PERCENTILES, np.percentile(values, PERCENTILES), strict=True):
                f[f"{key}_p{p}"] = float(v)
    return f


def site_features(case: PreparedCase, mask: np.ndarray) -> dict:
    spacing = case.meta.spacing_mm
    brain = case.image[0] != 0
    margin = ndimage.distance_transform_edt(~(mask > 0), sampling=spacing) <= SITE_MARGIN_MM
    tissue = brain & ~margin
    f: dict[str, float] = {
        f"brain_extent_{axis}_mm": (b - a) * s
        for axis, (a, b), s in zip("xyz", case.meta.brain_box, spacing, strict=True)
    }
    for c, sequence in enumerate(CHANNELS):
        values = np.asarray(case.image[c], dtype=np.float32)[tissue]
        key = sequence.value
        f[f"{key}_raw_mean"], f[f"{key}_raw_std"] = case.meta.raw_mean[c], case.meta.raw_std[c]
        if values.size < 10:
            continue
        for p, v in zip(SITE_PERCENTILES, np.percentile(values, SITE_PERCENTILES), strict=True):
            f[f"{key}_p{p}"] = float(v)
        f[f"{key}_skew"] = float(stats.skew(values))
        f[f"{key}_kurtosis"] = float(stats.kurtosis(values))
    return f
