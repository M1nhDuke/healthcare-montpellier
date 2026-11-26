"""Deterministic French SFR-structured report from case findings (docs/adr/0003, step 2).

Every number in the text comes straight from CaseFindings, formatted by the helpers below so
the validator can parse it back.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from minerva.pipeline.schema import CaseFindings, Classification, Lesion, Location, Segmentation
from minerva.reporting import glossary


@dataclass(frozen=True)
class ReportSettings:
    indication: str = "Non renseignée."
    # Below this top-class probability the conclusion hedges and asks for review.
    confidence_threshold: float = 0.7
    # Above this segmentation uncertainty the report asks for review; None disables it.
    uncertainty_threshold: float | None = None


@dataclass(frozen=True)
class Report:
    sections: dict[str, str]
    review_recommended: bool

    def to_text(self) -> str:
        body = "\n\n".join(f"{title.upper()}\n{text}" for title, text in self.sections.items())
        return f"{body}\n\n{glossary.DISCLAIMER}\n"


def fr_number(value: float, decimals: int = 1) -> str:
    """Round half up (Python's round() is half-to-even) and use a decimal comma."""
    rounded = Decimal(str(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    return f"{rounded:f}".replace(".", ",")


def fr_percent(fraction: float) -> str:
    return f"{fr_number(fraction * 100, 0)} %"


@dataclass(frozen=True)
class Assessment:
    """How sure the findings are; shared by the template and the validator."""

    low_confidence: bool
    uncertain_segmentation: bool

    @property
    def review(self) -> bool:
        return self.low_confidence or self.uncertain_segmentation


def assess(findings: CaseFindings, settings: ReportSettings) -> Assessment:
    seg, cls = findings.segmentation, findings.classification
    return Assessment(
        low_confidence=cls is not None and cls.confidence < settings.confidence_threshold,
        uncertain_segmentation=(
            seg is not None
            and seg.uncertainty is not None
            and settings.uncertainty_threshold is not None
            and seg.uncertainty > settings.uncertainty_threshold
        ),
    )


def render(findings: CaseFindings, settings: ReportSettings | None = None) -> Report:
    settings = settings or ReportSettings()
    seg, cls = findings.segmentation, findings.classification
    a = assess(findings, settings)

    technique = glossary.TECHNIQUE
    if seg is not None:
        technique += f" Segmentation automatisée : {seg.provenance.model}."

    sections = {
        "Indication": settings.indication,
        "Technique": technique,
        "Résultats": _results(seg, a.uncertain_segmentation),
        "Conclusion": _conclusion(seg, cls, a.low_confidence, a.review),
    }
    return Report(sections=sections, review_recommended=a.review)


def _results(seg: Segmentation | None, uncertain: bool) -> str:
    if seg is None:
        return "Segmentation non réalisée."
    if not seg.lesions:
        return "Pas de lésion tumorale segmentée par le modèle."

    lines = []
    if seg.multifocal:
        lines.append(f"Lésions multiples : {len(seg.lesions)} lésions distinctes.")
    else:
        lines.append("Lésion unique.")
    lines += [_lesion(lesion) for lesion in seg.lesions]
    if seg.multifocal:
        lines.append(f"Volume tumoral total : {fr_number(seg.total.whole_tumour_ml)} mL.")
    if uncertain:
        lines.append("Incertitude de segmentation élevée.")
    return "\n".join(lines)


def _lesion(lesion: Lesion) -> str:
    v = lesion.volumes
    text = (
        f"Lésion {lesion.index + 1} : volume total {fr_number(v.whole_tumour_ml)} mL, dont "
        f"{glossary.SUBREGIONS['enhancing']} {fr_number(v.enhancing_ml)} mL, "
        f"{glossary.SUBREGIONS['necrosis']} {fr_number(v.necrosis_ml)} mL, "
        f"{glossary.SUBREGIONS['oedema']} {fr_number(v.oedema_ml)} mL. "
        f"Plus grand diamètre : {fr_number(lesion.max_diameter_mm, 0)} mm. "
    )
    return text + _location(lesion.location)


def _location(location: Location | None) -> str:
    if location is None:
        return "Localisation : non déterminée."
    regions = sorted(location.lobes.items(), key=lambda item: item[1], reverse=True)
    region_text = ", ".join(f"{glossary.REGIONS[name]} ({fr_percent(f)})" for name, f in regions)
    return (
        f"Localisation : {glossary.HEMISPHERES[location.hemisphere]}"
        f"{' ; ' + region_text if region_text else ''}. "
        f"Franchissement de la ligne médiane : {'oui' if location.crosses_midline else 'non'}. "
        f"Contact ventriculaire : {'oui' if location.ventricular_contact else 'non'}."
    )


def _conclusion(
    seg: Segmentation | None, cls: Classification | None, low_confidence: bool, review: bool
) -> str:
    if seg is not None and not seg.lesions:
        lines = ["Absence de lésion tumorale détectée par le modèle."]
    else:
        lines = []
        if seg is not None:
            total = fr_number(seg.total.whole_tumour_ml)
            if seg.multifocal:
                lines.append(
                    f"Lésions tumorales intracrâniennes multiples ({len(seg.lesions)}), "
                    f"volume total {total} mL."
                )
            else:
                lines.append(f"Lésion tumorale intracrânienne unique, volume {total} mL.")
        lines.append(_tumour_type(cls, low_confidence))
    if review:
        lines.append("Relecture par un radiologue recommandée.")
    return "\n".join(lines)


def _tumour_type(cls: Classification | None, low_confidence: bool) -> str:
    if cls is None:
        return "Nature de la lésion non évaluée par le modèle."
    if not low_confidence:
        label = glossary.TUMOUR_TYPES[cls.predicted]
        probability = fr_percent(cls.confidence)
        return f"Aspect le plus compatible avec : {label} (probabilité estimée {probability})."
    ranked = sorted(cls.probabilities.items(), key=lambda item: item[1], reverse=True)
    options = ", ".join(f"{glossary.TUMOUR_TYPES[t]} ({fr_percent(p)})" for t, p in ranked)
    return f"Orientation incertaine : {options}."
