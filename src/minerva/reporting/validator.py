"""Report validator: checks a report's text against the case findings (docs/adr/0003, step 4).

It runs on the deterministic template's output, which must always pass, and on any LLM
rephrasing, which is shown only if it passes. It checks:

- structure: the four SFR sections, once each and in order, no text before them, and the
  disclaimer last;
- the indication, which is input data and must not be reworded;
- numbers: every number written must be a correct rounding of a findings value with the same
  unit (mL, mm, %, or a count), and every value the template states must still be stated;
- claims: laterality, regions, midline crossing, ventricular contact, number of lesions,
  absence of lesion, tumour type, hedging under low confidence, and the review flag;
- vocabulary: terms for things the models do not assess (other diagnoses, grade, treatment,
  certainty, sequences we did not use, mass effect, unlisted anatomy) are rejected.

It is deliberately strict. Rejecting a correct rephrasing only costs fluency, because the
template is shown instead; accepting a wrong one would put a false fact in a report.
Known limits: a number is matched against every findings value with the same unit, not
against the lesion or region it is written next to; negation is detected per clause from
simple cues; nuance is out of reach. The LLM judge (docs/adr/0005) is meant to cover those.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from minerva.pipeline.schema import CaseFindings, Hemisphere, TumourType
from minerva.reporting import glossary
from minerva.reporting.template import Assessment, ReportSettings, assess


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    excerpt: str = ""


@dataclass(frozen=True)
class ValidationResult:
    issues: tuple[Issue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def codes(self) -> list[str]:
        return [issue.code for issue in self.issues]


def fold(text: str) -> str:
    """Lower-case, strip accents, unify apostrophes and collapse whitespace, for matching."""
    decomposed = unicodedata.normalize("NFKD", text.replace("’", "'"))
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", plain.casefold()).strip()


# All patterns below run on folded text (lower case, no accents).
TYPE_TERMS = {
    TumourType.GLIOMA: re.compile(r"\bgliom\w*"),
    TumourType.MENINGIOMA: re.compile(r"\bmeningiom\w*"),
    # "lésion secondaire" is the usual French synonym for a metastasis.
    TumourType.METASTASIS: re.compile(r"\bmetasta\w*|\bsecondaires?\b"),
}
HEMISPHERE_TERMS = {
    Hemisphere.LEFT: re.compile(r"\bgauches?\b"),
    Hemisphere.RIGHT: re.compile(r"\bdroite?s?\b"),
    Hemisphere.BILATERAL: re.compile(r"\bbilatera\w*"),
}
# Keys match glossary.REGIONS, i.e. the names the atlas step writes into Location.lobes.
REGION_TERMS = {
    "frontal": re.compile(r"\bfront(?:o|al|ale|ales|aux)\b"),
    "parietal": re.compile(r"\bpariet(?:o|al|ale|ales|aux)\b"),
    "temporal": re.compile(r"\btempor(?:o|al|ale|ales|aux)\b"),
    "occipital": re.compile(r"\boccipit(?:o|al|ale|ales|aux)\b"),
    "insula": re.compile(r"\binsul(?:a|aire|aires)\b"),
    "deep_grey": re.compile(r"\bnoyaux? gris\b"),
    "cerebellum": re.compile(r"\bcervelet\b|\bcerebell\w*"),
    "brainstem": re.compile(r"\btronc cerebral\b"),
}
OUT_OF_SCOPE = {
    "diagnosis": re.compile(
        r"\bglioblastom\w*|\bastrocytom\w*|\boligodendrogliom\w*|\bependymom\w*"
        r"|\bmedulloblastom\w*|\blymphom\w*|\babces\b|\bcavernom\w*|\bschwannom\w*"
        r"|\bneurinom\w*|\bhemangio\w*|\bavc\b|\bischemi\w*|\binfarctus\b|\bdemyelinis\w*"
        r"|\bsclerose en plaques\b|\binfecti\w*|\binflammat\w*"
    ),
    "grade or molecular": re.compile(
        r"\bgrade\b|\boms\b|\bwho\b|\bidh\w*|\bmgmt\b|\bcodeletion\w*|\bmutation\w*"
    ),
    "management or prognosis": re.compile(
        r"\bbiops\w*|\bchirurg\w*|\bexerese\w*|\bresection\w*|\bradiotherap\w*"
        r"|\bchimiotherap\w*|\btraitements?\b|\bpronostic\w*|\bsurvie\b|\bcortico\w*"
    ),
    "certainty": re.compile(
        r"\bcertain(?:e|es|s|ement)?\b|\bconfirm\w*|\bpathognomonique\w*|\bformel\w*"
        r"|\bindiscutabl\w*|\btypique\w*|\bcaracteristique\w*|\bsans aucun doute\b"
    ),
    "imaging feature or technique": re.compile(
        r"\bkyst\w*|\bhemorragi\w*|\bsaignement\w*|\bcalcif\w*|\bdiffusion\b|\bperfusion\b"
        r"|\bspectroscop\w*|\bswi\b|\bsusceptibilite\w*|\bangio\w*|\badc\b|\btesla\b"
        r"|\bscanner\b|\btdm\b"
    ),
    "mass effect": re.compile(
        r"\beffet de masse\b|\bengagement\w*|\bhydrocephal\w*|\bdeviation\w*|\brefoul\w*"
    ),
    "anatomy": re.compile(
        r"\bcorps calleux\b|\bthalam\w*|\bhippocamp\w*|\bcapsule interne\b"
        r"|\bcentre semi-ovale\b|\bsylvien\w*|\bhypophys\w*|\bsellaire\w*|\bmesencephal\w*"
        r"|\bcontrolatera\w*|\bhomolatera\w*|\bipsilatera\w*"
    ),
}
_SINGLE = re.compile(r"\bunique\b|\bsolitaire\b|\bisolees?\b")
_MULTIPLE = re.compile(r"\bmultiples?\b|\bmultifoca\w*|\bmulticentri\w*|\bplusieurs\b")
_ABSENCE = re.compile(r"\babsence de lesion|\bpas de lesion|\baucune lesion|\bsans lesion")
_NOT_ASSESSED = re.compile(r"\bnon evalue\w*")
_HEDGE = re.compile(r"\bincertain\w*|\bindetermin\w*")
_POINTED = re.compile(r"\bcompatible\w*|\ben faveur\b|\bevocat\w*|\bsuggesti\w*|\bprobable\w*")
_REVIEW = re.compile(r"\brelecture\b|\brelire\b")
_MIDLINE = re.compile(r"\bligne mediane\b")
_VENTRICLE = re.compile(r"\bventricul\w*")
_NEGATION = re.compile(r"\bnon\b|\bpas\b|\bsans\b|\babsence\b|\baucun\w*|\bni\b|\bne\b|\bn'")
_CLAUSE = re.compile(r"[.;!?,]|\bet\b|\bmais\b")

_WORD_NUMBERS = {"deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8}
_NUMBER = re.compile(r"(?<!\w)(\d+(?:[.,]\d+)?|" + "|".join(_WORD_NUMBERS) + r")(?!\w)")
_UNIT = re.compile(
    r"\s*(%|pour ?cent|centimetres? cubes?|millilitres?|millimetres?|centimetres?|cm3|ml|cc|mm|cm)"
    r"(?![a-z0-9])"
)
_HEADINGS = {fold(title): title for title in glossary.SECTIONS}
_HEADING = re.compile(r"[#*_ ]*(" + "|".join(_HEADINGS) + r")[*_ ]*:?[*_ ]*")


@dataclass(frozen=True)
class Fact:
    label: str
    unit: str  # "mL", "mm", "%", or "" for counts and lesion numbers
    value: float
    required: bool  # the template states it, so a rephrasing must keep it


def facts(findings: CaseFindings, a: Assessment) -> list[Fact]:
    """Every value a report may state about these findings."""
    out: list[Fact] = []
    seg, cls = findings.segmentation, findings.classification
    if seg is not None and seg.lesions:
        for lesion in seg.lesions:
            n, v = lesion.index + 1, lesion.volumes
            out += [
                Fact(f"lesion {n} number", "", n, False),
                Fact(f"lesion {n} volume", "mL", v.whole_tumour_ml, True),
                Fact(f"lesion {n} core volume", "mL", v.tumour_core_ml, False),
                Fact(f"lesion {n} largest diameter", "mm", lesion.max_diameter_mm, True),
            ]
            for name in ("enhancing", "necrosis", "oedema"):
                value = getattr(v, f"{name}_ml")
                # A zero sub-volume may be rephrased as an absence ("sans nécrose").
                out.append(Fact(f"lesion {n} {name} volume", "mL", value, value > 0))
            if lesion.location is not None:
                for region, fraction in lesion.location.lobes.items():
                    out.append(
                        Fact(f"lesion {n} share in {region}", "%", fraction * 100, fraction > 0)
                    )
        t, many = seg.total, seg.multifocal
        out += [
            Fact("lesion count", "", len(seg.lesions), many),
            Fact("total volume", "mL", t.whole_tumour_ml, many),
            Fact("total core volume", "mL", t.tumour_core_ml, False),
        ]
        for name in ("enhancing", "necrosis", "oedema"):
            out.append(Fact(f"total {name} volume", "mL", getattr(t, f"{name}_ml"), False))
    if cls is not None:
        for tumour_type, p in cls.probabilities.items():
            shown = a.low_confidence or tumour_type is cls.predicted
            out.append(Fact(f"probability of {tumour_type.value}", "%", p * 100, shown))
    return out


def validate(
    text: str, findings: CaseFindings, settings: ReportSettings | None = None
) -> ValidationResult:
    settings = settings or ReportSettings()
    a = assess(findings, settings)
    parts = _split(text)
    issues = _check_structure(parts)

    bodies = [(title, fold(body)) for title, body in parts]
    disclaimer = fold(glossary.DISCLAIMER)
    last_title, last_body = bodies[-1]
    if last_body.endswith(disclaimer):
        bodies[-1] = (last_title, last_body[: -len(disclaimer)])
    else:
        issues.append(
            Issue("structure.disclaimer", "the disclaimer is missing, altered or not last")
        )

    for title, body in bodies:
        if title == "Indication" and body.strip() != fold(settings.indication):
            issues.append(
                Issue("indication.changed", "the indication differs from the input", body)
            )

    content = " ".join(body for title, body in bodies if title != "Indication")
    for stage in (findings.segmentation, findings.classification):
        if stage is not None:  # model names such as "nnunetv2-3d_fullres" are not numbers
            content = content.replace(fold(stage.provenance.model), " ")
    issues += _check_numbers(content, findings, a)
    issues += _check_claims(content, findings, a)
    issues += _check_vocabulary(content)
    return ValidationResult(tuple(issues))


def _split(text: str) -> list[tuple[str | None, str]]:
    """(section title, raw body) in document order; title None for text before any heading."""
    parts: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in text.splitlines():
        heading = _HEADING.fullmatch(fold(line))
        if heading:
            parts.append((_HEADINGS[heading.group(1)], []))
        else:
            parts[-1][1].append(line)
    return [(title, "\n".join(lines)) for title, lines in parts]


def _check_structure(parts: list[tuple[str | None, str]]) -> list[Issue]:
    issues = []
    preamble = parts[0][1].strip()
    if preamble:
        issues.append(Issue("structure.preamble", "text before the first section", preamble[:80]))
    titles = [title for title, _ in parts[1:]]
    for title in glossary.SECTIONS:
        count = titles.count(title)
        if count == 0:
            issues.append(Issue("structure.missing_section", f"section {title} is missing"))
        elif count > 1:
            issues.append(Issue("structure.duplicate_section", f"section {title} appears {count}x"))
    if sorted(titles) == sorted(glossary.SECTIONS) and titles != list(glossary.SECTIONS):
        issues.append(Issue("structure.order", f"sections out of order: {titles}"))
    return issues


@dataclass(frozen=True)
class _Number:
    value: float
    unit: str
    tolerance: float
    excerpt: str


def _numbers(content: str) -> list[_Number]:
    found = []
    for m in _NUMBER.finditer(content):
        raw = m.group(1)
        if raw in _WORD_NUMBERS:
            value, decimals = float(_WORD_NUMBERS[raw]), 0
        else:
            plain = raw.replace(",", ".")
            value, decimals = float(plain), len(plain.partition(".")[2])
        unit_match = _UNIT.match(content, m.end())
        unit, scale = _unit(unit_match.group(1)) if unit_match else ("", 1.0)
        # A written number must be a correct rounding of the true value at its own precision.
        tolerance = 0.5 * 10**-decimals * scale
        found.append(_Number(value * scale, unit, tolerance, _excerpt(content, *m.span())))
    return found


def _unit(raw: str) -> tuple[str, float]:
    if raw == "%" or raw.startswith("pour"):
        return "%", 1.0
    if raw in ("ml", "cm3", "cc") or raw.startswith("millilitre") or "cube" in raw:
        return "mL", 1.0
    if raw == "mm" or raw.startswith("millimetre"):
        return "mm", 1.0
    return "mm", 10.0  # cm


def _matches(number: _Number, fact: Fact) -> bool:
    return number.unit == fact.unit and abs(number.value - fact.value) <= number.tolerance + 1e-6


def _check_numbers(content: str, findings: CaseFindings, a: Assessment) -> list[Issue]:
    allowed, numbers = facts(findings, a), _numbers(content)
    issues = [
        Issue("number.unsupported", f"{n.value:g} {n.unit or '(no unit)'} is not in the findings",
              n.excerpt)
        for n in numbers
        if not any(_matches(n, fact) for fact in allowed)
    ]  # fmt: skip
    issues += [
        Issue("number.missing", f"{fact.label} ({fact.value:.4g} {fact.unit}) is not stated")
        for fact in allowed
        if fact.required and not any(_matches(n, fact) for n in numbers)
    ]
    return issues


def _check_claims(content: str, findings: CaseFindings, a: Assessment) -> list[Issue]:
    seg, cls = findings.segmentation, findings.classification
    lesions = seg.lesions if seg is not None else []
    located = [lesion.location for lesion in lesions if lesion.location is not None]
    issues: list[Issue] = []

    sides = {location.hemisphere for location in located}
    allowed_sides = set(sides)
    if Hemisphere.BILATERAL in sides:
        allowed_sides |= {Hemisphere.LEFT, Hemisphere.RIGHT}
    if {Hemisphere.LEFT, Hemisphere.RIGHT} <= sides:
        allowed_sides.add(Hemisphere.BILATERAL)
    issues += _check_mentions("laterality", HEMISPHERE_TERMS, content, allowed_sides, sides)

    regions = {name for location in located for name in location.lobes}
    stated = {name for location in located for name, f in location.lobes.items() if f > 0}
    issues += _check_mentions("region", REGION_TERMS, content, regions, stated)

    crosses = any(location.crosses_midline for location in located) if located else None
    touches = any(location.ventricular_contact for location in located) if located else None
    issues += _check_polarity("midline", _MIDLINE, content, crosses)
    issues += _check_polarity("ventricle", _VENTRICLE, content, touches)

    if seg is not None:
        n = len(lesions)
        if (m := _MULTIPLE.search(content)) and n <= 1:
            issues.append(Issue("multiplicity.contradiction", "describes several lesions",
                                _excerpt(content, *m.span())))  # fmt: skip
        if (m := _SINGLE.search(content)) and n != 1:
            issues.append(Issue("multiplicity.contradiction", "describes a single lesion",
                                _excerpt(content, *m.span())))  # fmt: skip
        absence = _ABSENCE.search(content)
        if lesions and absence:
            issues.append(Issue("absence.contradiction", "says no lesion was found",
                                _excerpt(content, *absence.span())))  # fmt: skip
        if not lesions and not absence:
            issues.append(Issue("absence.missing", "does not say that no lesion was found"))

    if cls is None:
        allowed_types: set[TumourType] = set()
    elif a.low_confidence:
        allowed_types = set(TumourType)
    else:
        allowed_types = {cls.predicted}
    issues += _check_mentions("type", TYPE_TERMS, content, allowed_types, allowed_types)
    if cls is None and lesions and not _NOT_ASSESSED.search(content):
        issues.append(Issue("type.missing_not_assessed", "does not say the type was not assessed"))
    if a.low_confidence:
        if not _HEDGE.search(content):
            issues.append(Issue("hedging.missing", "the uncertain type is not presented as such"))
        if m := _POINTED.search(content):
            issues.append(Issue("hedging.overclaim", "the uncertain type is presented as likely",
                                _excerpt(content, *m.span())))  # fmt: skip
    # Asking for review when the findings don't require it is over-cautious, not unsafe.
    if a.review and not _REVIEW.search(content):
        issues.append(Issue("review.missing", "the review recommendation is missing"))
    return issues


def _check_mentions(kind: str, terms: dict, content: str, allowed: set, required: set) -> list:
    issues = []
    for key, pattern in terms.items():
        label = getattr(key, "value", key)
        match = pattern.search(content)
        if match and key not in allowed:
            issues.append(Issue(f"{kind}.unsupported", f"mentions {label}, not in the findings",
                                _excerpt(content, *match.span())))  # fmt: skip
        if not match and key in required:
            issues.append(Issue(f"{kind}.missing", f"does not mention {label}"))
    return issues


def _check_polarity(kind: str, pattern: re.Pattern, content: str, truth: bool | None) -> list:
    """Compare affirmed/denied mentions (per clause) with the findings; truth None = unknown."""
    clauses = [c.strip() for c in _CLAUSE.split(content) if pattern.search(c)]
    if truth is None:
        if clauses:
            return [Issue(f"{kind}.unsupported", f"states {kind} status without location data",
                          clauses[0])]  # fmt: skip
        return []
    if not clauses:
        return [Issue(f"{kind}.missing", f"does not state {kind} status")]
    affirmed = [c for c in clauses if not _NEGATION.search(c)]
    if truth and not affirmed:
        return [Issue(f"{kind}.contradiction", f"denies {kind} involvement", clauses[0])]
    if not truth and affirmed:
        return [Issue(f"{kind}.contradiction", f"affirms {kind} involvement", affirmed[0])]
    return []


def _check_vocabulary(content: str) -> list[Issue]:
    issues = []
    for category, pattern in OUT_OF_SCOPE.items():
        if m := pattern.search(content):
            issues.append(Issue("term.out_of_scope", f"{category} term the models do not assess",
                                _excerpt(content, *m.span())))  # fmt: skip
    return issues


def _excerpt(text: str, start: int, end: int) -> str:
    return text[max(0, start - 30) : end + 20].strip()
