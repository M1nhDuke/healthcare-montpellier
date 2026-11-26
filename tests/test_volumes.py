import nibabel as nib
import numpy as np
import pytest
from conftest import synthetic_mask, write_synthetic_case

from minerva.data.catalog import load_catalog
from minerva.data.volumes import CaseCache, crop_at, prepare, uncrop
from minerva.pipeline.run import inputs_from_case_dir


def _brain_in_box():
    image = np.zeros((4, 20, 20, 10), dtype=np.float32)
    image[:, 5:15, 4:12, 2:8] = np.arange(1, 5, dtype=np.float32)[:, None, None, None] * 10
    image[0, 5, 4, 2] = 99  # make channel 0 non-constant
    mask = np.zeros((20, 20, 10), dtype=np.int16)
    mask[8:10, 6:8, 3:5] = 3
    return image, mask


def test_prepare_crops_to_brain_and_zscores_inside_it():
    image, mask = _brain_in_box()
    case = prepare("c", image, mask, nib.Nifti1Image(image[0], np.eye(4)))

    assert case.image.shape == (4, 10, 8, 6)
    assert case.meta.brain_box == ((5, 15), (4, 12), (2, 8))
    assert case.image[0].mean() == pytest.approx(0, abs=1e-5)
    assert case.image[0].std() == pytest.approx(1, abs=1e-5)
    assert case.meta.raw_mean[1] == pytest.approx(20)
    assert np.array_equal(uncrop(case.mask, case.meta), mask)


def test_prepare_rejects_empty_images():
    image = np.zeros((4, 4, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="empty"):
        prepare("c", image, None, nib.Nifti1Image(image[0], np.eye(4)))


def test_crop_at_zero_pads_outside_the_array():
    array = np.arange(1, 28).reshape(3, 3, 3)
    out = crop_at(array, (0, 0, 0), (3, 3, 3))
    assert out.shape == (3, 3, 3)
    assert out[0, 0, 0] == 0 and out[1, 1, 1] == array[0, 0, 0]


def test_cache_round_trip(tmp_path):
    case_id, inputs = inputs_from_case_dir(write_synthetic_case(tmp_path / "raw"))
    seg = tmp_path / "raw" / case_id / f"{case_id}-seg.nii.gz"
    cache = CaseCache(tmp_path / "cache")

    first = cache.get(case_id, inputs, seg)
    second = cache.get(case_id, inputs, seg)

    assert first.image.dtype == np.float16
    assert np.array_equal(np.asarray(second.mask), synthetic_mask())
    assert second.meta == first.meta


def test_catalog_subset_keeps_every_tumour_type(synthetic_dataset):
    catalog = load_catalog(synthetic_dataset)
    subset = catalog.ids("val", limit=3)
    assert sorted(catalog.label(i) for i in subset) == ["glioma", "meningioma", "metastasis"]
    assert catalog.ids("val", limit=2, seed=1) == catalog.ids("val", limit=2, seed=1)
