# Plan

## Ownership
One owner per module. The others review.

| Role | Owns |
|---|---|
| Scientist A | segmentation, detection |
| Scientist B | classification, explainability |
| Engineer A | preprocessing, pipeline + schema, HPC/Slurm |
| Engineer B | reporting (glossary, template, LLM, validator), Gradio demo |
| (5th member) | evaluation, write-up |

With 3 people, merge the two engineer roles.

## Milestones
- **M0**: download the data, freeze the split, define the case-findings schema, set up the environment and CI.
- **M1**: a thin end-to-end slice: one nnU-Net fold → mask-derived facts → deterministic French template → Gradio. Done before any model tuning.
- **M2**: all 5 nnU-Net folds, the SegResNet comparison, both classifiers, the shortcut check, the benchmark tables.
- **M3**: LLM rephrasing + validator, explainability, hedging driven by uncertainty, the atlas localisation polished.
- **M4**: report evaluation ([ADR 0005](adr/0005-evaluation-without-clinician.md)), the raw-input preprocessing stretch, the scaling analysis, the write-up.

## Testing
- pytest unit tests for fact extraction from masks, atlas localisation, the template and the validator.
- Golden-file tests on 2–3 fixed cases.
- An end-to-end smoke test on a tiny synthetic volume.
- No tests for training code.
