import pytest
from conftest import (
    CONFIDENT,
    LESION_LEFT_FRONTAL,
    LESION_RIGHT_TEMPORAL,
    LESION_UNLOCATED,
    UNSURE,
    make_findings,
)

from minerva.evaluation.corruptions import CORRUPTIONS, detection_rates
from minerva.reporting.template import ReportSettings, render
from minerva.reporting.validator import validate

SETTINGS = ReportSettings(uncertainty_threshold=0.1)
CASES = {
    "multifocal-confident": make_findings([LESION_LEFT_FRONTAL, LESION_UNLOCATED], CONFIDENT),
    "single-unsure-uncertain": make_findings([LESION_RIGHT_TEMPORAL], UNSURE, uncertainty=0.3),
    "no-lesion": make_findings([]),
    "unlocated-unclassified": make_findings([LESION_UNLOCATED.model_copy(update={"index": 0})]),
}


@pytest.mark.parametrize("corruption", CORRUPTIONS, ids=lambda c: c.name)
def test_validator_catches_every_corruption(corruption):
    applied = 0
    for name, findings in CASES.items():
        text = render(findings, SETTINGS).to_text()
        corrupted = corruption.apply(text, findings)
        if corrupted is None:
            continue
        assert corrupted != text, f"{corruption.name} changed nothing on {name}"
        applied += 1
        codes = validate(corrupted, findings, SETTINGS).codes
        assert any(code.startswith(corruption.expected) for code in codes), (name, codes)
    assert applied, f"{corruption.name} applies to none of the test cases"


def test_detection_rates_report_full_coverage_on_test_cases():
    rates, template_failures = detection_rates(list(CASES.values()), SETTINGS)
    assert template_failures == []
    assert all(r["caught"] == r["applicable"] for r in rates.values())
