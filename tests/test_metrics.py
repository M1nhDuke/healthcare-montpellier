import numpy as np
import pytest
from conftest import LABELS, synthetic_mask

from minerva.evaluation.classification import shortcut_verdict
from minerva.evaluation.metrics import (
    HD95_EMPTY_PENALTY_MM,
    classification_scores,
    dice,
    hd95,
    segmentation_scores,
)


def test_dice_edge_cases():
    a = np.zeros((4, 4, 4), dtype=bool)
    b = a.copy()
    assert dice(a, b) == 1.0
    a[0, 0, 0] = True
    assert dice(a, b) == 0.0
    b[0, 0, 0] = b[1, 0, 0] = True
    assert dice(a, b) == pytest.approx(2 / 3)


def test_hd95_of_shifted_cube_equals_shift():
    a = np.zeros((20, 20, 20), dtype=bool)
    a[5:10, 5:10, 5:10] = True
    b = np.roll(a, 2, axis=0)
    assert hd95(a, b, (1.0, 1.0, 1.0)) == pytest.approx(2.0)
    assert hd95(a, b, (2.0, 1.0, 1.0)) == pytest.approx(4.0)


def test_hd95_empty_cases():
    empty, full = np.zeros((4, 4, 4), bool), np.ones((4, 4, 4), bool)
    assert hd95(empty, empty, (1, 1, 1)) == 0.0
    assert hd95(empty, full, (1, 1, 1)) == HD95_EMPTY_PENALTY_MM


def test_perfect_segmentation_scores():
    scores = segmentation_scores(synthetic_mask(), synthetic_mask(), (1, 1, 1), LABELS)
    assert all(scores[f"dice_{r}"] == 1.0 for r in ("WT", "TC", "ET"))
    assert all(scores[f"hd95_{r}"] == 0.0 for r in ("WT", "TC", "ET"))


def test_classification_scores():
    pytest.importorskip("sklearn")
    classes = ["glioma", "meningioma", "metastasis"]
    y = ["glioma", "glioma", "meningioma", "metastasis"]
    p = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    s = classification_scores(y, p, classes)
    assert s["accuracy"] == 0.75
    assert s["balanced_accuracy"] == pytest.approx((0.5 + 1 + 1) / 3)
    assert s["confusion"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_shortcut_verdict():
    assert "Shortcut risk" in shortcut_verdict(0.6)
    assert "No strong shortcut" in shortcut_verdict(0.35)
