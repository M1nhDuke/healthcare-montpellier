# 0006 — One source of truth for the environment and tooling

**Status:** Accepted

## Decision
- `pyproject.toml` holds all dependencies, with optional extras such as `dev`, `demo` and `llm`.
- `environments.yml` is a thin conda wrapper for HPC: it installs Python, then runs `pip install -e .` with the CUDA PyTorch wheel index.
- Delete `requirements.txt`.
- Tooling: ruff and pytest run in GitHub Actions on every PR. Work goes through feature branches and PR review.
- Experiments run as Slurm job scripts in `scripts/`, with Hydra/OmegaConf configs from `configs/` and Weights & Biases tracking (offline mode plus later sync if compute nodes have no internet).
