"""Render an axial slice with the segmentation overlaid, for the demo viewer."""

from __future__ import annotations

import numpy as np

# RGB per sub-region, close to the usual BraTS colour convention.
COLOURS = {
    "necrosis": (255, 220, 0),
    "oedema": (0, 200, 80),
    "enhancing": (230, 30, 30),
}


def intensity_window(volume: np.ndarray) -> tuple[float, float]:
    """1st-99th percentile of non-zero voxels (BraTS volumes are zero outside the brain)."""
    brain = volume[volume > 0]
    if brain.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(brain, [1, 99])
    return float(low), float(max(high, low + 1e-6))


def overlay_slice(
    volume: np.ndarray,
    mask: np.ndarray | None,
    z: int,
    labels: dict[str, int],
    window: tuple[float, float] | None = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """Return slice ``z`` as an upright uint8 RGB image of shape (Y, X, 3)."""
    low, high = window or intensity_window(volume)
    grey = np.clip((volume[:, :, z] - low) / (high - low), 0, 1)
    rgb = np.repeat(grey[..., None], 3, axis=2) * 255

    if mask is not None:
        labelled = mask[:, :, z]
        for name, colour in COLOURS.items():
            selected = labelled == labels[name]
            rgb[selected] = (1 - alpha) * rgb[selected] + alpha * np.asarray(colour)

    # Voxel axes are (x, y); rotate so anterior is up as in a radiology viewer.
    return np.rot90(rgb).astype(np.uint8)
