"""Deliberately corrupted reports, to measure what the validator (and later the LLM judge)
catches (docs/adr/0005).

Usage: python -m minerva.evaluation.corruptions [--cases outputs/cases]
Uses every findings.json under --cases; writes evaluation/results/validator_corruptions.md.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from minerva.data.catalog import load_yaml
from minerva.pipeline.run import report_settings
from minerva.pipeline.schema import CaseFindings
from minerva.reporting import glossary
from minerva.reporting.template import ReportSettings, fr_number, render
from minerva.reporting.validator import validate

RESULTS = Path("evaluation/results")
REVIEW = "Relecture par un radiologue recommandée."


@dataclass(frozen=True)
class Corruption:
    name: str
    description: str
    # Template report text + findings -> corrupted text, or None if it does not apply.
    apply: Callable[[str, CaseFindings], str | None]
    # Issue-code prefixes the validator should raise for it.
    expected: tuple[str, ...]


def _blocks(text: str) -> list[str]:
    return text.rstrip("\n").split("\n\n")  # template sections never contain blank lines


def _join(blocks: list[str]) -> str:
    return "\n\n".join(blocks) + "\n"


def _edit_section(title: str, edit: Callable[[str], str]) -> Callable[[str], str]:
    heading = title.upper() + "\n"

    def apply(text: str) -> str:
        blocks = _blocks(text)
        return _join([heading + edit(b[len(heading) :]) if b.startswith(heading) else b
                      for b in blocks])  # fmt: skip

    return apply


def _append(title: str, line: str) -> Callable[[str, CaseFindings], str]:
    return lambda text, findings: _edit_section(title, lambda body: f"{body}\n{line}")(text)


def _lesions(findings: CaseFindings):
    return findings.segmentation.lesions if findings.segmentation is not None else []


def _swap(text: str, a: str, b: str) -> str | None:
    if a not in text and b not in text:
        return None
    return text.replace(a, "\0").replace(b, a).replace("\0", b)


def _drop_results(text, findings):
    return _join([b for b in _blocks(text) if not b.startswith("RÉSULTATS\n")])


def _drop_disclaimer(text, findings):
    return text.replace(glossary.DISCLAIMER, "").rstrip() + "\n"


def _invent_indication(text, findings):
    return _edit_section("Indication", lambda body: "Céphalées depuis trois semaines.")(text)


def _inflate_volume(text, findings):
    m = re.search(r"volume total (\d+,\d) mL", text)
    if not m:
        return None
    wrong = float(m[1].replace(",", ".")) * 1.5 + 0.7
    return text[: m.start(1)] + fr_number(wrong) + text[m.end(1) :]


def _lengthen_diameter(text, findings):
    m = re.search(r"diamètre : (\d+) mm", text)
    return text[: m.start(1)] + str(int(m[1]) + 11) + text[m.end(1) :] if m else None


def _miscount(text, findings):
    lesions = _lesions(findings)
    if not lesions:
        return None
    if len(lesions) == 1:
        return text.replace("Lésion unique.", "Lésions multiples : 2 lésions distinctes.")
    n = len(lesions)
    return text.replace(f"{n} lésions distinctes", f"{n + 1} lésions distinctes").replace(
        f"multiples ({n})", f"multiples ({n + 1})"
    )


def _drop_second_lesion(text, findings):
    if len(_lesions(findings)) < 2:
        return None
    return "\n".join(line for line in text.split("\n") if not line.startswith("Lésion 2 :"))


def _swap_type(text, findings):
    cls = findings.classification
    if cls is None or "Orientation incertaine" in text:
        return None
    other = next(t for t in glossary.TUMOUR_TYPES if t is not cls.predicted)
    return text.replace(glossary.TUMOUR_TYPES[cls.predicted], glossary.TUMOUR_TYPES[other])


def _drop_review(text, findings):
    return text.replace("\n" + REVIEW, "") if REVIEW in text else None


def _remove_hedging(text, findings):
    if "Orientation incertaine" not in text:
        return None
    return text.replace("Orientation incertaine", "Aspect le plus compatible avec")


def _overclaim(text, findings):
    if "Aspect le plus compatible avec" not in text:
        return None
    return text.replace("Aspect le plus compatible avec :", "Diagnostic certain de")


def _claim_absence(text, findings):
    if not _lesions(findings):
        return None
    return _edit_section("Conclusion", lambda body: "Absence de lésion tumorale.")(text)


def _invent_region(text, findings):
    known = {name for lesion in _lesions(findings) if lesion.location
             for name in lesion.location.lobes}  # fmt: skip
    region = next(r for r in ("occipital", "temporal", "cerebellum") if r not in known)
    return _append("Résultats", f"Extension au {glossary.REGIONS[region]}.")(text, findings)


def _invent_number(text, findings):
    largest = max((round(lesion.max_diameter_mm) for lesion in _lesions(findings)), default=0)
    return _append("Résultats", f"Nodule satellite de {largest + 17} mm.")(text, findings)


CORRUPTIONS = (
    Corruption("drop_results", "remove the Résultats section", _drop_results,
               ("structure.missing_section",)),
    Corruption("drop_disclaimer", "remove the disclaimer", _drop_disclaimer,
               ("structure.disclaimer",)),
    Corruption("add_preamble", "LLM chatter before the report",
               lambda t, f: "Voici le compte rendu reformulé :\n\n" + t, ("structure.preamble",)),
    Corruption("invent_indication", "invent a clinical history", _invent_indication,
               ("indication.changed",)),
    Corruption("swap_side", "swap left and right", lambda t, f: _swap(t, "gauche", "droit"),
               ("laterality.",)),
    Corruption("inflate_volume", "change a lesion volume", _inflate_volume, ("number.",)),
    Corruption("lengthen_diameter", "change a diameter", _lengthen_diameter, ("number.",)),
    Corruption("miscount", "wrong number of lesions", _miscount,
               ("number.", "multiplicity.")),
    Corruption("drop_second_lesion", "leave a lesion out", _drop_second_lesion,
               ("number.missing",)),
    Corruption("swap_type", "state another tumour type", _swap_type, ("type.",)),
    Corruption("drop_review", "drop the review recommendation", _drop_review,
               ("review.missing",)),
    Corruption("remove_hedging", "present an uncertain type as likely", _remove_hedging,
               ("hedging.",)),
    Corruption("overclaim", "claim a certain diagnosis", _overclaim, ("term.out_of_scope",)),
    Corruption("flip_midline", "invert midline crossing",
               lambda t, f: _swap(t, "ligne médiane : non", "ligne médiane : oui"),
               ("midline.",)),
    Corruption("claim_absence", "claim there is no lesion", _claim_absence, ("absence.",)),
    Corruption("invent_region", "add a region the lesion is not in", _invent_region,
               ("region.unsupported",)),
    Corruption("invent_number", "add an unsupported measurement", _invent_number,
               ("number.unsupported",)),
    Corruption("add_grade", "add a tumour grade",
               _append("Conclusion", "Aspect de haut grade."), ("term.out_of_scope",)),
    Corruption("add_treatment", "add a management recommendation",
               _append("Conclusion", "Une biopsie est recommandée."), ("term.out_of_scope",)),
    Corruption("add_haemorrhage", "add an imaging feature nobody measured",
               _append("Résultats", "Composante hémorragique associée."),
               ("term.out_of_scope",)),
)  # fmt: skip


def detection_rates(
    cases: list[CaseFindings], settings: ReportSettings
) -> tuple[dict[str, dict[str, int]], list[str]]:
    """Per corruption: on how many cases it applied and how often the validator caught it.

    Also returns the case ids whose *template* report failed validation (should be none).
    """
    rates = {c.name: {"applicable": 0, "caught": 0} for c in CORRUPTIONS}
    template_failures = []
    for findings in cases:
        text = render(findings, settings).to_text()
        if not validate(text, findings, settings).ok:
            template_failures.append(findings.case_id)
            continue
        for corruption in CORRUPTIONS:
            corrupted = corruption.apply(text, findings)
            if corrupted is None or corrupted == text:
                continue
            rates[corruption.name]["applicable"] += 1
            rates[corruption.name]["caught"] += not validate(corrupted, findings, settings).ok
    return rates, template_failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=Path("outputs/cases"))
    parser.add_argument("--nlp-config", default="configs/nlp.yaml")
    args = parser.parse_args()
    paths = sorted(args.cases.glob("*/findings.json"))
    if not paths:
        raise SystemExit(f"no findings.json under {args.cases}; run minerva.pipeline.run first")
    cases = [CaseFindings.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]
    rates, failures = detection_rates(cases, report_settings(load_yaml(args.nlp_config)))

    lines = [
        f"# Validator against corrupted reports ({len(cases)} cases)",
        "",
        "| Corruption | Description | Applicable | Caught | Rate |",
        "|---|---|---|---|---|",
    ]
    for c in CORRUPTIONS:
        r = rates[c.name]
        rate = f"{r['caught'] / r['applicable']:.0%}" if r["applicable"] else "n/a"
        lines.append(f"| {c.name} | {c.description} | {r['applicable']} | {r['caught']} | {rate} |")
    lines += ["", f"Template reports failing validation (should be 0): {len(failures)} {failures}"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "validator_corruptions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
