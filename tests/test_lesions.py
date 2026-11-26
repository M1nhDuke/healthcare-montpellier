import math

import numpy as np
import pytest
from conftest import LABELS, synthetic_mask

from minerva.detection.lesions import extract_lesions, max_diameter_mm


def test_lesions_are_split_sorted_and_measured():
    lesions, total = extract_lesions(synthetic_mask(), (1.0, 1.0, 1.0), LABELS, min_volume_ml=0.005)

    assert len(lesions) == 2
    big, small = lesions
    assert big.index == 0 and small.index == 1
    assert big.volumes.whole_tumour_ml == pytest.approx(0.512)
    assert big.volumes.enhancing_ml == pytest.approx(0.056)
    assert big.volumes.necrosis_ml == pytest.approx(0.008)
    assert big.volumes.oedema_ml == pytest.approx(0.448)
    assert big.bbox_voxels == ((2, 2, 2), (9, 9, 9))
    assert big.max_diameter_mm == pytest.approx(math.sqrt(3) * 7)
    assert small.volumes.enhancing_ml == pytest.approx(0.008)
    assert total.whole_tumour_ml == pytest.approx(0.520)  # noise voxel excluded


def test_noise_is_kept_without_threshold():
    lesions, _ = extract_lesions(synthetic_mask(), (1.0, 1.0, 1.0), LABELS)
    assert len(lesions) == 3


def test_corner_touching_voxels_are_one_lesion():
    mask = np.zeros((4, 4, 4), dtype=np.int16)
    mask[0, 0, 0] = mask[1, 1, 1] = LABELS["enhancing"]
    lesions, _ = extract_lesions(mask, (1.0, 1.0, 1.0), LABELS)
    assert len(lesions) == 1


def test_anisotropic_spacing_scales_volume_and_diameter():
    mask = np.zeros((4, 4, 4), dtype=np.int16)
    mask[0:2, 0, 0] = LABELS["oedema"]
    lesions, total = extract_lesions(mask, (2.0, 1.0, 1.0), LABELS)
    assert total.oedema_ml == pytest.approx(0.004)
    assert lesions[0].max_diameter_mm == pytest.approx(2.0)


def test_empty_mask_has_no_lesions():
    lesions, total = extract_lesions(np.zeros((4, 4, 4)), (1.0, 1.0, 1.0), LABELS)
    assert lesions == [] and total.whole_tumour_ml == 0


def test_unknown_labels_are_rejected():
    mask = np.zeros((4, 4, 4), dtype=np.int16)
    mask[0, 0, 0] = 4  # BraTS 2021 used 4 for enhancing tumour
    with pytest.raises(ValueError, match="unknown labels"):
        extract_lesions(mask, (1.0, 1.0, 1.0), LABELS)


def test_max_diameter_of_flat_lesion():
    xs, ys = np.meshgrid(np.arange(10), np.arange(10))
    points = np.stack([xs.ravel(), ys.ravel(), np.zeros(100)], axis=1).astype(float)
    assert max_diameter_mm(points) == pytest.approx(math.sqrt(2) * 9)
