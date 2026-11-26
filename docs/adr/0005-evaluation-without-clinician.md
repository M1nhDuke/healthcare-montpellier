# 0005 — Evaluating reports without a clinician

**Status:** Accepted

## Context
There are no French reference reports and no clinician on the team.

## Decision
- **Automatic checks:** the validator's fact-consistency rate, SFR section completeness and glossary compliance.
- **LLM-as-judge:** use a different model family from the rephrasing model, scoring a written rubric (factual consistency, completeness, clarity, appropriate hedging).
- **Judge validation:** build a set of deliberately corrupted reports (wrong side, wrong volume, missing section) and show the judge catches them. The set is `src/minerva/evaluation/corruptions.py` (20 named corruptions). The validator is held to it in the tests, and `python -m minerva.evaluation.corruptions` reports its catch rate on real cases.
- A native French speaker on the team rates **fluency only**.
- Optional: ask a local medical school or CHU radiology department for an informal read-through of a few reports.

## Consequences
- The write-up must state the lack of clinical evaluation openly as a limitation.
