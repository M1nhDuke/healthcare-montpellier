import math

import numpy as np
import pytest
from conftest import LABELS, FakeSegmenter, synthetic_mask, tiny_profile, write_synthetic_case

from minerva.classification.common import (
    CLASSES,
    largest_lesion_centre,
    read_predictions,
    to_classification,
    write_predictions,
)
from minerva.classification.features import site_features, tumour_features
from minerva.data.catalog import load_catalog
from minerva.data.volumes import CaseCache
from minerva.pipeline.run import inputs_from_case_dir, run_case
from minerva.pipeline.schema import Provenance, TumourType

PROV = Provenance(model="test", version="0")


def _cached_case(tmp_path):
    case_id, inputs = inputs_from_case_dir(write_synthetic_case(tmp_path / "raw"))
    seg = tmp_path / "raw" / case_id / f"{case_id}-seg.nii.gz"
    return CaseCache(tmp_path / "cache").get(case_id, inputs, seg)


def test_tumour_features(tmp_path):
    case = _cached_case(tmp_path)
    f = tumour_features(case, np.asarray(case.mask), LABELS)

    assert f["n_lesions"] == 3
    assert f["wt_ml"] == pytest.approx(0.521)
    assert f["largest_frac"] == pytest.approx(0.512 / 0.521)
    assert f["t1c_enhancing_mean"] == f["t1c_enhancing_mean"]  # not NaN
    assert 0 < f["depth_min_mm"] <= f["depth_mean_mm"]


def test_tumour_features_without_tumour_are_nan_not_errors(tmp_path):
    case = _cached_case(tmp_path)
    f = tumour_features(case, np.zeros_like(case.mask), LABELS)
    assert f["n_lesions"] == 0 and math.isnan(f["et_frac"])


def test_site_features_ignore_the_tumour(tmp_path):
    case = _cached_case(tmp_path)
    mask = np.asarray(case.mask)
    image = np.array(case.image)
    image[:, mask > 0] = 1000  # wildly change the tumour itself
    changed = type(case)(image, case.mask, case.meta)
    assert site_features(changed, mask) == site_features(case, mask)


def test_largest_lesion_centre():
    assert largest_lesion_centre(synthetic_mask()) == (5, 5, 5)
    assert largest_lesion_centre(np.zeros((4, 6, 8))) == (2, 3, 4)


def test_prediction_files_round_trip(tmp_path):
    p = np.array([[0.2, 0.3, 0.5], [0.9, 0.05, 0.05]])
    write_predictions(tmp_path / "p.csv", ["a", "b"], p)
    ids, back = read_predictions(tmp_path / "p.csv")
    assert ids == ["a", "b"] and np.allclose(back, p)


def test_to_classification_renormalises():
    c = to_classification(np.array([0.2, 0.2, 0.6000004]), PROV)
    assert c.predicted is TumourType.METASTASIS
    assert sum(c.probabilities.values()) == pytest.approx(1)


def test_radiomics_train_predict_and_pipeline(synthetic_dataset, tmp_path):
    pytest.importorskip("xgboost")
    from minerva.classification.radiomics import RadiomicsClassifier, RadiomicsModel, feature_table

    catalog = load_catalog(synthetic_dataset)
    cache = CaseCache(tmp_path / "cache")
    ids = catalog.ids("train")
    rows = feature_table("tumour", catalog, cache, ids, LABELS, None, tmp_path / "f.csv")
    assert (tmp_path / "f.csv").exists()
    # The cached CSV gives the same rows (as strings) on the second call.
    again = feature_table("tumour", catalog, cache, ids, LABELS, None, tmp_path / "f.csv")
    assert [r["case_id"] for r in again] == ids

    model = RadiomicsModel.fit(rows, [catalog.label(i) for i in ids], "tumour")
    model.save(tmp_path / "model")
    probabilities = RadiomicsModel.load(tmp_path / "model").predict_proba(again)
    assert probabilities.shape == (3, len(CLASSES))

    case_id = ids[0]
    result = run_case(
        case_id, catalog.inputs(case_id), FakeSegmenter(), tmp_path / "out", LABELS,
        classifier=RadiomicsClassifier(tmp_path / "model", LABELS),
    )  # fmt: skip
    assert result.findings.classification is not None
    assert "Aspect le plus compatible avec" in result.final.text or (
        "Orientation incertaine" in result.final.text
    )


def test_cnn_trains_and_classifies(synthetic_dataset, tmp_path):
    pytest.importorskip("monai")
    from minerva.classification.cnn import CnnClassifier, train

    best = train(tiny_profile(tmp_path / "cache"), synthetic_dataset, tmp_path / "cnn")
    catalog = load_catalog(synthetic_dataset)
    case_id = catalog.ids("val")[0]
    classification = CnnClassifier(best, device="cpu", amp=False)(
        case_id, catalog.inputs(case_id), catalog.seg_path(case_id)
    )
    assert sum(classification.probabilities.values()) == pytest.approx(1)
    assert (tmp_path / "cnn" / "metrics.jsonl").read_text().count("\n") == 2
