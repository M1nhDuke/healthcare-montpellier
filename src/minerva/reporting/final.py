"""Choose the report text to show (docs/adr/0003): an LLM rephrasing only if it validates,
otherwise the deterministic template. The LLM step itself arrives in M3; anything with the
``Rephraser`` signature can be plugged in.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

from minerva.pipeline.schema import CaseFindings
from minerva.reporting.template import Report, ReportSettings, render
from minerva.reporting.validator import Issue, ValidationResult, validate

Rephraser = Callable[[str], str]  # full report text in, full report text out


class TemplateValidationError(RuntimeError):
    """The deterministic template produced a report its own validator rejects: a bug."""


@dataclass(frozen=True)
class FinalReport:
    report: Report  # the template's sections and review flag
    text: str  # what is shown and stored
    source: str  # "template" or "llm"
    rejected: ValidationResult | None = None  # why an LLM candidate was not used

    def summary(self) -> dict:
        return {
            "source": self.source,
            "review_recommended": self.report.review_recommended,
            "rejected_llm_issues": [asdict(i) for i in self.rejected.issues]
            if self.rejected
            else [],
        }


def finalise_report(
    findings: CaseFindings,
    settings: ReportSettings | None = None,
    rephrase: Rephraser | None = None,
) -> FinalReport:
    settings = settings or ReportSettings()
    report = render(findings, settings)
    text = report.to_text()
    check = validate(text, findings, settings)
    if not check.ok:
        raise TemplateValidationError("; ".join(f"{i.code}: {i.message}" for i in check.issues))
    if rephrase is None:
        return FinalReport(report, text, "template")

    try:
        candidate = rephrase(text)
    except Exception as error:  # any LLM failure falls back to the template
        rejected = ValidationResult((Issue("llm.error", f"{type(error).__name__}: {error}"),))
        return FinalReport(report, text, "template", rejected)
    result = validate(candidate, findings, settings)
    if result.ok:
        return FinalReport(report, candidate, "llm")
    return FinalReport(report, text, "template", result)
