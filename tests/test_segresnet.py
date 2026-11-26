import numpy as np
import pytest
from conftest import tiny_profile

pytest.importorskip("monai")

from minerva.data.catalog import load_catalog  # noqa: E402
from minerva.pipeline.run import load_mask  # noqa: E402
from minerva.segmentation.segresnet import SegResNetSegmenter, train  # noqa: E402


def test_segresnet_trains_and_predicts_on_the_original_grid(synthetic_dataset, tmp_path):
    best = train(tiny_profile(tmp_path / "cache"), synthetic_dataset, tmp_path / "run")
    assert best.exists() and (tmp_path / "run" / "last.pt").exists()

    catalog = load_catalog(synthetic_dataset)
    case_id = catalog.ids("val")[0]
    segmenter = SegResNetSegmenter(best, device="cpu", amp=False)
    mask, spacing = load_mask(segmenter(case_id, catalog.inputs(case_id), tmp_path / "pred"))

    assert mask.shape == (32, 32, 16) and spacing == (1.0, 1.0, 1.0)
    assert set(np.unique(mask)) <= {0, 1, 2, 3}
