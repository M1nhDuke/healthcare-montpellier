import os
from pathlib import Path

import pytest
from conftest import CONFIDENT, LESION_LEFT_FRONTAL, LESION_UNLOCATED, UNSURE
from conftest import make_findings as _findings

from minerva.reporting.glossary import DISCLAIMER, SECTIONS
from minerva.reporting.template import ReportSettings, fr_number, render

GOLDEN = Path(__file__).parent / "golden"


def assert_golden(name: str, text: str) -> None:
    path = GOLDEN / name
    if os.environ.get("UPDATE_GOLDEN"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert text == path.read_text(encoding="utf-8")


def test_multifocal_confident_report_matches_golden():
    report = render(_findings([LESION_LEFT_FRONTAL, LESION_UNLOCATED], CONFIDENT))
    assert_golden("report_multifocal_confident.txt", report.to_text())
    assert not report.review_recommended


def test_low_confidence_hedges_and_asks_for_review():
    report = render(_findings([LESION_LEFT_FRONTAL], UNSURE))
    conclusion = report.sections["Conclusion"]
    assert (
        "Orientation incertaine : gliome (45 %), métastase (40 %), méningiome (15 %)." in conclusion
    )
    assert "Relecture par un radiologue recommandée." in conclusion
    assert report.review_recommended


def test_high_segmentation_uncertainty_asks_for_review():
    findings = _findings([LESION_LEFT_FRONTAL], CONFIDENT, uncertainty=0.3)
    assert not render(findings).review_recommended  # threshold disabled by default
    report = render(findings, ReportSettings(uncertainty_threshold=0.1))
    assert "Incertitude de segmentation élevée." in report.sections["Résultats"]
    assert report.review_recommended


def test_no_lesion_report():
    report = render(_findings([]))
    assert report.sections["Résultats"] == "Pas de lésion tumorale segmentée par le modèle."
    assert report.sections["Conclusion"] == "Absence de lésion tumorale détectée par le modèle."


def test_missing_classification_is_stated():
    report = render(_findings([LESION_LEFT_FRONTAL]))
    assert "Nature de la lésion non évaluée par le modèle." in report.sections["Conclusion"]


def test_every_report_has_sfr_sections_and_disclaimer():
    report = render(_findings([LESION_UNLOCATED.model_copy(update={"index": 0})], CONFIDENT))
    assert tuple(report.sections) == SECTIONS
    assert report.to_text().rstrip().endswith(DISCLAIMER)


@pytest.mark.parametrize(
    ("value", "decimals", "text"),
    [(12.34, 1, "12,3"), (3.25, 1, "3,3"), (2.5, 0, "3"), (37.6, 0, "38"), (0.0, 1, "0,0")],
)
def test_french_number_format(value, decimals, text):
    assert fr_number(value, decimals) == text
