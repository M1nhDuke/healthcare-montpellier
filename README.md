# An end-to-end pipeline from brain MRI scans to French-standard medical reports

## 1. Project Description

Minerva takes a multi-sequence 3D brain MRI (T1, T1ce, T2, FLAIR) of a patient with a suspected brain tumour and produces a structured radiology report in French, following the SFR (Société Française de Radiologie) layout: *Indication / Technique / Résultats / Conclusion*.

The pipeline:

1. **Preprocessing**: BraTS-format NIfTI input (skull-stripped, co-registered to SRI24, 1 mm isotropic). Raw DICOM/NIfTI ingestion (conversion, co-registration, skull stripping) is a stretch goal.
2. **Segmentation** (core model): voxel masks of enhancing tumour, necrosis and oedema.
3. **Detection**: lesion count, bounding boxes and multifocality, derived from the mask's connected components (no separate detector).
4. **Classification**: tumour type (glioma / meningioma / metastasis) with probabilities.
5. **Localisation**: hemisphere, lobe(s), midline crossing and ventricular contact, from a lobe atlas mapped into SRI24.
6. **Explainability**: segmentation uncertainty, Grad-CAM and SHAP. Low confidence changes the report's wording (hedged phrasing plus a *« relecture recommandée »* flag).
7. **Reporting**: facts are written to a versioned JSON schema and filled into a French SFR template. An LLM may optionally rephrase the text, and a validator then checks every number and claim against the JSON.

> ⚠️ **Decision support / research only.** Minerva is not a medical device and has not been clinically validated. Every generated report carries this disclaimer.

Deliverables: a live demo (Gradio), per-stage benchmarks, and a write-up.

## 2. Datasets

- **BraTS 2023**: the adult glioma, meningioma and metastasis subsets. They provide segmentation labels, and the subset a case comes from gives its tumour-type label.
- Patient-level train/val/test split, **frozen at project start**. The demo only shows test-split cases.
- Data is **never committed**. Each team member downloads it by hand with their own Synapse account (see [docs/m2-laptop.md](docs/m2-laptop.md), step 1). Check the BraTS data-use terms before publishing any trained weights or outputs.

See [ADR 0001](docs/adr/0001-dataset-brats-2023.md).

## 3. Models

| Stage | Production | Comparison / baseline |
|---|---|---|
| Segmentation | nnU-Net v2 `3d_fullres`, 5-fold ensemble | MONAI SegResNet |
| Classification | 3D ResNet-18 on tumour-centred crop | Hand-crafted radiomics-style features + XGBoost |
| Report rephrasing | Local open-weight French-capable LLM (pluggable interface) | Deterministic template only |
| Report evaluation | Automatic validator checks + LLM-as-judge (different model family) | — |

See [ADR 0002](docs/adr/0002-segmentation-centric-stages.md), [ADR 0003](docs/adr/0003-hybrid-report-generation.md), [ADR 0004](docs/adr/0004-local-first-llm.md), [ADR 0005](docs/adr/0005-evaluation-without-clinician.md).

## 4. File structure

```
configs/         Per-stage YAML configs and hardware profiles (laptop.yaml, hpc.yaml)
data/            Local datasets and the preprocessed-array cache (gitignored)
docs/            Architecture decision records (adr/), plan, laptop/WSL runbook
evaluation/      Benchmark tables written by src/minerva/evaluation (results/)
notebooks/       EDA, segmentation visualisation, scaling analysis
outputs/         Models, predictions, per-case reports (gitignored)
scripts/         Slurm job scripts (not written yet)
src/minerva/
  data/          Dataset index, frozen split, catalog, brain-crop/normalise cache
  preprocessing/ Raw DICOM/NIfTI chain (stretch goal, empty for now)
  segmentation/  nnU-Net export/inference, MONAI SegResNet
  detection/     Lesion extraction from masks
  classification/ Radiomics + XGBoost, 3D CNN, site-shortcut probe
  explainability/ Uncertainty, Grad-CAM, SHAP (M3, empty for now)
  reporting/     Glossary, French SFR template, report validator (LLM rephrasing in M3)
  evaluation/    Metrics, benchmark scripts, corrupted-report suite for the validator
  pipeline/      Case-findings schema, end-to-end orchestration, overlay rendering
  demo/          Gradio app
tests/           pytest: deterministic modules, golden files, training and end-to-end smoke tests
```

### Getting started

```bash
uv venv --python 3.11 && uv pip install -e ".[dev]"   # add ,seg,cls,demo,tracking as needed
uv run --no-sync pytest

# After downloading the BraTS 2023 GLI / MEN / MET training sets into data/raw/:
uv run --no-sync python -m minerva.data.index --check-headers   # writes data/index.json
uv run --no-sync python -m minerva.data.split                   # writes configs/split_brats2023.json (frozen)
```

On HPC: `conda env create -f environments.yml`. On Windows with Smart App Control on, PyTorch can't load natively; use WSL2 (see [docs/m2-laptop.md](docs/m2-laptop.md)).

Training every model and producing the benchmark tables (M2): see [docs/m2-laptop.md](docs/m2-laptop.md). Every training and prediction command takes `--profile laptop` (the default) or `--profile hpc`. The profile sets the nnU-Net trainer and folds, and the laptop profile trains on a 300-case subset, so use the same profile for training and prediction.

Once models are trained:

```bash
python -m minerva.pipeline.run data/raw/<...>/BraTS-GLI-xxxxx-000   # -> outputs/cases/<id>/{findings.json,report.txt}
python -m minerva.demo.app                                          # Gradio demo (needs the `demo` extra)
```

## 5. Tech stack

<<<<<<< Updated upstream
=======
- Python, PyTorch, nnU-Net v2, MONAI, XGBoost, scikit-learn (SHAP planned for M3)
- Pydantic for the case-findings schema
- OmegaConf configs, Weights & Biases tracking (optional, offline mode on HPC if needed), Slurm
- Gradio demo
- pytest, ruff, GitHub Actions
- Environment: `pyproject.toml` holds the dependencies. `environments.yml` is a thin conda wrapper for HPC that installs Python, then the package with the CUDA 12.8 PyTorch wheels. See [ADR 0006](docs/adr/0006-single-source-environment.md).

>>>>>>> Stashed changes
## 6. Credits
