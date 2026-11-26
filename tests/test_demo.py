"""Demo wiring test: the Gradio app runs the pipeline on uploaded files (fake segmenter)."""

import pytest
from conftest import FakeSegmenter, write_synthetic_case

gr = pytest.importorskip("gradio")
app = pytest.importorskip("minerva.demo.app")


def test_demo_builds():
    assert isinstance(app.build(), gr.Blocks)


def test_analyse_uploaded_case(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "make_segmenter", FakeSegmenter)
    monkeypatch.setattr(app, "make_classifier", lambda: None)
    case_dir = write_synthetic_case(tmp_path)
    uploads = [str(p) for p in case_dir.glob("*.nii.gz") if not p.name.endswith("-seg.nii.gz")]

    state, slider, image, report, findings_path = app.analyse(None, uploads)

    assert image.shape == (32, 32, 3)
    assert "Lésion 1 : volume total" in report
    assert findings_path.endswith("findings.json")


def test_uploads_from_two_cases_are_rejected(tmp_path):
    a = write_synthetic_case(tmp_path, "BraTS-GLI-00001-000")
    b = write_synthetic_case(tmp_path, "BraTS-GLI-00002-000")
    uploads = [str(next(a.glob("*-t1n.nii.gz"))), str(next(b.glob("*-t1c.nii.gz")))]
    with pytest.raises(gr.Error):
        app.inputs_from_uploads(uploads)
