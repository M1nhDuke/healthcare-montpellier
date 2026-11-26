import numpy as np
import pytest
from conftest import (
    CONFIDENT,
    LESION_LEFT_FRONTAL,
    LESION_RIGHT_TEMPORAL,
    LESION_UNLOCATED,
    REPORT_PROV,
    UNSURE,
    make_findings,
)

from minerva.pipeline.schema import (
    CaseFindings,
    Classification,
    Hemisphere,
    Lesion,
    Location,
    Segmentation,
    Sequence,
    TumourType,
    Volumes,
)
from minerva.reporting import glossary
from minerva.reporting.final import TemplateValidationError, finalise_report
from minerva.reporting.template import Report, ReportSettings, render
from minerva.reporting.validator import (
    HEMISPHERE_TERMS,
    REGION_TERMS,
    TYPE_TERMS,
    fold,
    validate,
)

MULTIFOCAL = make_findings([LESION_LEFT_FRONTAL, LESION_UNLOCATED], CONFIDENT)
SINGLE_UNSURE = make_findings([LESION_UNLOCATED.model_copy(update={"index": 0})], UNSURE)

# A hand-written rephrasing of the MULTIFOCAL report: different wording, same facts.
PARAPHRASE = f"""INDICATION
Non renseignée.

TECHNIQUE
IRM cérébrale comprenant des séquences T1, T1 après injection de gadolinium, T2 et T2 FLAIR, \
analysées par segmentation automatisée.

RÉSULTATS
On identifie deux lésions distinctes.
La première lésion, située dans l'hémisphère gauche, intéresse le lobe frontal (62 %) et le \
lobe pariétal (30 %). Elle mesure 28,8 mL au total, avec une composante prenant le contraste \
de 5,5 mL, une composante nécrotique ou non rehaussée de 3,3 mL et un hypersignal FLAIR \
péri-lésionnel de 20,0 mL ; son plus grand diamètre est de 38 mm. Elle ne franchit pas la \
ligne médiane et elle est au contact du système ventriculaire.
La seconde lésion mesure 1,5 mL (composante prenant le contraste 0,5 mL, hypersignal FLAIR \
1,0 mL), pour un plus grand diamètre de 12 mm ; sa localisation n'est pas déterminée.
Le volume tumoral total est de 30,3 mL.

CONCLUSION
Lésions tumorales intracrâniennes multiples (2 lésions), volume total 30,3 mL.
Aspect le plus compatible avec une métastase (probabilité estimée 85 %).

{glossary.DISCLAIMER}
"""

PARAPHRASE_UNSURE = f"""INDICATION
Non renseignée.

TECHNIQUE
IRM cérébrale avec séquences T1, T1 après injection de gadolinium, T2 et T2 FLAIR.

RÉSULTATS
Lésion unique de 1,5 mL, comprenant une composante prenant le contraste de 0,5 mL et un \
hypersignal FLAIR péri-lésionnel de 1,0 mL, sans composante nécrotique. Plus grand \
diamètre : 12 mm. Localisation non déterminée.

CONCLUSION
Lésion tumorale intracrânienne unique de 1,5 mL.
Orientation incertaine entre gliome (45 %), métastase (40 %) et méningiome (15 %).
Relecture par un radiologue recommandée.

{glossary.DISCLAIMER}
"""


def _check(text, findings, settings=None):
    return validate(text, findings, settings)


def _template(findings, settings=None):
    return render(findings, settings).to_text()


@pytest.mark.parametrize(
    ("findings", "settings"),
    [
        (MULTIFOCAL, None),
        (SINGLE_UNSURE, None),
        (make_findings([]), None),
        (make_findings([LESION_LEFT_FRONTAL]), None),
        (make_findings([LESION_RIGHT_TEMPORAL], CONFIDENT, 0.3),
         ReportSettings(uncertainty_threshold=0.1)),
    ],
    ids=["multifocal", "single-unsure", "no-lesion", "no-classifier", "uncertain-segmentation"],
)  # fmt: skip
def test_template_reports_pass(findings, settings):
    result = _check(_template(findings, settings), findings, settings)
    assert result.ok, result.issues


def _random_findings(rng: np.random.Generator) -> tuple[CaseFindings, ReportSettings]:
    regions, sides = list(glossary.REGIONS), list(Hemisphere)
    lesions = []
    for i in range(int(rng.integers(0, 4))):
        voxels = [int(v) for v in rng.integers(0, 30000, size=3)]
        voxels[1] = voxels[1] or 1  # a lesion has at least one voxel
        location = None
        if rng.random() < 0.6:
            k = int(rng.integers(0, 4))
            names = [regions[j] for j in rng.permutation(len(regions))[:k]]
            shares = rng.dirichlet(np.ones(k)) * rng.uniform(0.3, 1.0) if k else []
            location = Location(
                hemisphere=sides[int(rng.integers(3))],
                lobes={name: float(s) for name, s in zip(names, shares, strict=True)},
                crosses_midline=bool(rng.random() < 0.3),
                ventricular_contact=bool(rng.random() < 0.5),
            )
        lesions.append(
            Lesion(
                index=i,
                volumes=Volumes(necrosis_ml=voxels[0] * 0.001, oedema_ml=voxels[1] * 0.001,
                                enhancing_ml=voxels[2] * 0.001),
                bbox_voxels=((0, 0, 0), (1, 1, 1)),
                max_diameter_mm=float(rng.uniform(0, 90)),
                location=location,
            )
        )  # fmt: skip
    segmentation = None
    if rng.random() < 0.9:
        segmentation = Segmentation(
            provenance=REPORT_PROV,
            mask_path="mask.nii.gz",
            lesions=lesions,
            total=Volumes(
                necrosis_ml=sum(lesion.volumes.necrosis_ml for lesion in lesions),
                oedema_ml=sum(lesion.volumes.oedema_ml for lesion in lesions),
                enhancing_ml=sum(lesion.volumes.enhancing_ml for lesion in lesions),
            ),
            uncertainty=float(rng.uniform(0, 0.5)) if rng.random() < 0.5 else None,
        )
    classification = None
    if segmentation is not None and lesions and rng.random() < 0.7:
        p = rng.dirichlet(np.ones(3) * rng.uniform(0.3, 3))
        classification = Classification(
            provenance=REPORT_PROV,
            probabilities={t: float(v) for t, v in zip(TumourType, p, strict=True)},
        )
    findings = CaseFindings(
        case_id="c",
        inputs={"sequences": {s: f"{s.value}.nii.gz" for s in Sequence}},
        segmentation=segmentation,
        classification=classification,
    )
    settings = ReportSettings(
        indication=["Non renseignée.", "Céphalées depuis 3 semaines."][int(rng.integers(2))],
        confidence_threshold=float(rng.uniform(0.4, 0.9)),
        uncertainty_threshold=float(rng.uniform(0, 0.5)) if rng.random() < 0.5 else None,
    )
    return findings, settings


def test_template_always_passes_on_random_findings():
    rng = np.random.default_rng(2026)
    for _ in range(500):
        findings, settings = _random_findings(rng)
        text = _template(findings, settings)
        result = _check(text, findings, settings)
        assert result.ok, f"{result.issues}\n\n{text}"


@pytest.mark.parametrize(
    ("text", "findings"), [(PARAPHRASE, MULTIFOCAL), (PARAPHRASE_UNSURE, SINGLE_UNSURE)]
)
def test_faithful_paraphrases_pass(text, findings):
    result = _check(text, findings)
    assert result.ok, result.issues


@pytest.mark.parametrize(
    ("old", "new", "ok"),
    [
        ("volume total 28,8 mL", "volume total 28,75 mL", True),  # more precision
        ("volume total 28,8 mL", "volume total 29 mL", True),  # coarser but correct rounding
        ("volume total 28,8 mL", "volume total 30 mL", False),  # wrong at its precision
        ("diamètre : 38 mm", "diamètre : 3,8 cm", True),
        ("volume total 28,8 mL", "volume total 28,8 cm³", True),
        ("2 lésions distinctes", "deux lésions distinctes", True),
        ("2 lésions distinctes", "trois lésions distinctes", False),
        ("Franchissement de la ligne médiane : non.", "Sans franchissement de la ligne médiane.",
         True),
        ("Franchissement de la ligne médiane : non.", "La lésion franchit la ligne médiane.",
         False),
        ("RÉSULTATS\n", "**Résultats :**\n", True),  # lenient on heading formatting
        ("CONCLUSION\n", "## Conclusion\n", True),
        ("hémisphère gauche", "hémisphère gauche, contrôlatéral au cervelet", False),
    ],
)  # fmt: skip
def test_targeted_edits(old, new, ok):
    text = _template(MULTIFOCAL)
    assert old in text
    result = _check(text.replace(old, new, 1), MULTIFOCAL)
    assert result.ok is ok, result.issues


def test_structure_issues():
    text = _template(MULTIFOCAL)
    blocks = text.rstrip("\n").split("\n\n")
    reordered = "\n\n".join([blocks[1], blocks[0], *blocks[2:]]) + "\n"
    assert "structure.order" in _check(reordered, MULTIFOCAL).codes
    duplicated = text.replace("CONCLUSION\n", "CONCLUSION\nVoir plus bas.\n\nCONCLUSION\n")
    assert "structure.duplicate_section" in _check(duplicated, MULTIFOCAL).codes
    no_headings = text.replace("RÉSULTATS\n", "").replace("CONCLUSION\n", "")
    assert _check(no_headings, MULTIFOCAL).codes.count("structure.missing_section") == 2


def test_numbers_are_attributed_by_unit_only():
    # Known limit: a correct value moved to the wrong place still passes the validator.
    text = _template(MULTIFOCAL).replace("lobe frontal (62 %), lobe pariétal (30 %)",
                                         "lobe frontal (30 %), lobe pariétal (62 %)")  # fmt: skip
    assert _check(text, MULTIFOCAL).ok


@pytest.mark.parametrize(
    ("terms", "display"),
    [
        (TYPE_TERMS, glossary.TUMOUR_TYPES),
        (HEMISPHERE_TERMS, glossary.HEMISPHERES),
        (REGION_TERMS, glossary.REGIONS),
    ],
    ids=["types", "hemispheres", "regions"],
)
def test_every_glossary_term_is_recognised(terms, display):
    assert set(terms) == set(display)
    for key, phrase in display.items():
        assert terms[key].search(fold(phrase)), phrase


def test_finalise_uses_template_without_llm():
    final = finalise_report(MULTIFOCAL)
    assert final.source == "template" and final.text == _template(MULTIFOCAL)


def test_finalise_accepts_faithful_llm_output():
    final = finalise_report(MULTIFOCAL, rephrase=lambda text: PARAPHRASE)
    assert final.source == "llm" and final.text == PARAPHRASE


def test_finalise_falls_back_on_unfaithful_llm_output():
    final = finalise_report(MULTIFOCAL, rephrase=lambda text: text.replace("gauche", "droit"))
    assert final.source == "template" and final.text == _template(MULTIFOCAL)
    assert any(code.startswith("laterality.") for code in final.rejected.codes)
    assert final.summary()["rejected_llm_issues"]


def test_finalise_falls_back_when_llm_fails():
    def broken(text):
        raise TimeoutError("model server not reachable")

    final = finalise_report(MULTIFOCAL, rephrase=broken)
    assert final.source == "template" and final.rejected.codes == ["llm.error"]


def test_finalise_refuses_an_invalid_template(monkeypatch):
    def buggy_render(findings, settings=None):
        report = render(findings, settings)
        sections = dict(report.sections)
        sections["Conclusion"] = sections["Conclusion"].replace("30,3", "31,3")
        return Report(sections, report.review_recommended)

    monkeypatch.setattr("minerva.reporting.final.render", buggy_render)
    with pytest.raises(TemplateValidationError, match="number"):
        finalise_report(MULTIFOCAL)
