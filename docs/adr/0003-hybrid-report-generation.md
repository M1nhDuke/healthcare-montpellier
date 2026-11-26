# 0003 — Hybrid report generation with a fact validator

**Status:** Accepted

## Context
The report must be in French and follow the SFR layout (Indication / Technique / Résultats / Conclusion). The system is decision support, so every statement has to be traceable to model outputs.

## Decision
1. Every module reads and writes a versioned **case-findings JSON schema** (Pydantic, in `src/pipeline/`). It holds volumes, lesions, location, type probabilities, uncertainty and provenance. This schema is the first engineering deliverable.
2. A deterministic French SFR **template** renders the findings into the report.
3. An optional **LLM step** may only rephrase the rendered report.
4. A **validator** rejects any output whose numbers or claims don't match the JSON, or that uses terms outside the glossary. If the LLM is unavailable or its output is rejected, the deterministic template is the fallback.
5. With no clinician on the team, the **glossary and template** come from published sources (SFR / SFNR guidance, French neuroradiology literature and teaching material). Every term is cited.

## Implementation (M3)
- `src/minerva/reporting/validator.py` checks structure (the four sections in order, no preamble, the disclaimer last), that the indication is unchanged, and the numbers: every number must be a correct rounding, at its written precision, of a findings value with the same unit, and every value the template states must still be there. It also checks the claims (laterality, regions, midline, ventricles, lesion count, absence, tumour type, hedging, review flag) and rejects out-of-scope terms (other diagnoses, grade, treatment, certainty, unused sequences, mass effect, unlisted anatomy).
- `src/minerva/reporting/final.py` validates the template first. A template that fails is a bug and raises `TemplateValidationError`, so an unchecked report is never shown. An LLM candidate is used only if it passes; otherwise, or if the LLM call fails, the template is used. The reason for the rejection is saved in `report_validation.json`.
- It is strict on purpose: a false rejection only costs fluency. Known limits: a number is matched against all values with the same unit, not the lesion it is written next to, and negation is detected per clause from simple cues. The LLM judge ([0005](0005-evaluation-without-clinician.md)) is meant to cover attribution and nuance.

## Consequences
- Report quality never depends on the LLM. The LLM only improves fluency.
- The validator and fact extraction are safety-critical, so they get the most test coverage.
