# 0004 — Local-first LLM behind a pluggable interface

**Status:** Accepted

## Context
French health-data rules (GDPR, and HDS certification for hosting health data) rule out sending real patient data to arbitrary cloud APIs. The LLM's only job is constrained rephrasing ([0003](0003-hybrid-report-generation.md)).

## Decision
- Put the LLM behind a provider interface, configured in `configs/nlp.yaml`.
- The default is an open-weight model that handles French well (around 7–24B parameters), run locally or on HPC.
- A cloud provider can be plugged in for development on public data only.

## Consequences
- This gives a credible deployment story for French hospitals.
- Model weights must be downloaded and served on HPC, which adds some infrastructure work for the pipeline owner.
