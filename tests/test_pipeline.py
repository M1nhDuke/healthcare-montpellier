"""End-to-end smoke tests on a tiny synthetic case, with a fake segmenter in place of nnU-Net."""

import json

import numpy as np
import pytest
from conftest import LABELS, FakeSegmenter, synthetic_mask, write_synthetic_case

from minerva.pipeline.run import inputs_from_case_dir, run_case
from minerva.pipeline.schema import CaseFindings
from minerva.pipeline.visual import COLOURS, overlay_slice


def test_run_case_writes_valid_findings_and_report(tmp_path):
    case_id, inputs = inputs_from_case_dir(write_synthetic_case(tmp_path / "raw"))

    result = run_case(
        case_id, inputs, FakeSegmenter(), tmp_path / "out", LABELS, min_lesion_ml=0.005
    )

    restored = CaseFindings.model_validate_json(result.findings_path.read_text(encoding="utf-8"))
    assert restored == result.findings
    assert len(restored.segmentation.lesions) == 2
    text = result.report_path.read_text(encoding="utf-8")
    assert "Lésions multiples : 2 lésions distinctes." in text
    assert "Volume tumoral total : 0,5 mL." in text
    assert "Nature de la lésion non évaluée par le modèle." in text
    validation = json.loads((tmp_path / "out" / "report_validation.json").read_text())
    assert validation["source"] == "template" and validation["rejected_llm_issues"] == []


def test_inputs_from_case_dir_requires_all_sequences(tmp_path):
    case_dir = write_synthetic_case(tmp_path)
    next(case_dir.glob("*-t2f.nii.gz")).unlink()
    with pytest.raises(FileNotFoundError, match="t2f"):
        inputs_from_case_dir(case_dir)


def test_overlay_is_upright_rgb_with_label_colours():
    mask = synthetic_mask()
    volume = np.ones(mask.shape, dtype=np.float32)

    image = overlay_slice(volume, mask, z=5, labels=LABELS, window=(0, 2))

    assert image.shape == (32, 32, 3) and image.dtype == np.uint8
    # Voxel (x=5, y=5) is necrosis; after rot90 it sits at row 31 - 5, column 5.
    pixel = image[26, 5].astype(float)
    expected = 0.55 * 127.5 + 0.45 * np.asarray(COLOURS["necrosis"])
    assert np.allclose(pixel, expected, atol=1)
