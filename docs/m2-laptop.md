# Running M2 on a laptop GPU

This uses the `laptop` hardware profile ([configs/laptop.yaml](../configs/laptop.yaml)), sized for one 8 GB NVIDIA GPU and 32 GB of RAM. On HPC, pass `--profile hpc` everywhere instead.

The GPU can only run one training job at a time. The radiomics models and the site probe run on the CPU, so start them while a GPU job is training.

Commands are shown for PowerShell, run from the repository root.

## 0. Environment

### WSL2 (Ubuntu): use this when Windows blocks PyTorch's DLLs

If Smart App Control is on, native Windows can't load PyTorch's CUDA DLLs (`WinError 4551`). WSL2 runs the same Linux setup as HPC, and the GPU is visible inside it (check with `nvidia-smi`).

```bash
# Inside Ubuntu (wsl -d Ubuntu-26.04)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11 ~/.venvs/minerva          # keep the venv on the Linux filesystem, not /mnt/e
export VIRTUAL_ENV=~/.venvs/minerva
cd /mnt/e/Hackathons/AI2F-Minerva
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[seg,cls,demo,dev]"
~/.venvs/minerva/bin/python -m pytest
```

Run every command below from the same shell, as `~/.venvs/minerva/bin/python -m ...` (Bash syntax instead of PowerShell).

For real training, two settings matter:
- **Speed:** `/mnt/e` goes through a slow Windows bridge. Copy the repository into the Linux filesystem (`rsync -a --exclude .venv /mnt/e/Hackathons/AI2F-Minerva/ ~/AI2F-Minerva/`) so `data/`, `data/cache/` and the nnU-Net folders get native disk speed.
- **Memory:** by default WSL gets half the RAM (about 15 GB here). nnU-Net preprocessing and several DataLoader workers may need more. To raise it, put `[wsl2]` and `memory=24GB` on two lines in `%UserProfile%\.wslconfig`, then run `wsl --shutdown`.

### Native Windows

```powershell
uv venv --python 3.11
uv pip install torch --index-url https://download.pytorch.org/whl/cu128   # Blackwell needs CUDA >= 12.8 builds
uv pip install -e ".[seg,cls,demo,dev]"
uv run --no-sync python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 1. Data (M0, once)

Download the BraTS 2023 GLI, MEN and MET training sets into `data/raw/`. Then build the index and freeze the split:

```powershell
uv run --no-sync python -m minerva.data.index --check-headers
uv run --no-sync python -m minerva.data.split
```

Keep `configs/split_brats2023.json` once it exists. It is the frozen split.

## 2. nnU-Net (production segmenter)

```powershell
$env:nnUNet_raw = "E:\nnunet\raw"; $env:nnUNet_preprocessed = "E:\nnunet\preprocessed"; $env:nnUNet_results = "E:\nnunet\results"
uv run --no-sync python -m minerva.segmentation.nnunet export --profile laptop
uv run --no-sync nnUNetv2_plan_and_preprocess -d 501 -c 3d_fullres -np 8 --verify_dataset_integrity
uv run --no-sync nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_100epochs
uv run --no-sync python -m minerva.segmentation.nnunet predict --profile laptop --part val
```

`export` copies the 300 profile cases (a stratified subset of train), so plan for several GB under `nnUNet_raw` and more under `nnUNet_preprocessed`. If nnU-Net's default plan does not fit in 8 GB, close other GPU programs first. Windows uses part of the GPU memory for the display.

## 3. SegResNet (comparison)

```powershell
uv run --no-sync python -m minerva.segmentation.segresnet train --profile laptop
uv run --no-sync python -m minerva.segmentation.segresnet predict --profile laptop --part val
```

The first run builds `data/cache/` (brain-cropped float16 arrays), which the CNN reuses.

## 4. Classifiers and the shortcut probe

```powershell
# CPU: start these while a GPU job runs
uv run --no-sync python -m minerva.classification.radiomics train --features tumour
uv run --no-sync python -m minerva.classification.radiomics predict --features tumour --part val
uv run --no-sync python -m minerva.classification.radiomics train --features site
uv run --no-sync python -m minerva.classification.radiomics predict --features site --part val

# GPU
uv run --no-sync python -m minerva.classification.cnn train --profile laptop
uv run --no-sync python -m minerva.classification.cnn predict --profile laptop --part val

# End to end: classify from nnU-Net's predicted masks instead of the ground truth
uv run --no-sync python -m minerva.classification.radiomics predict --features tumour --part val --mask-dir outputs/predictions/nnunet/val
uv run --no-sync python -m minerva.classification.cnn predict --profile laptop --part val --mask-dir outputs/predictions/nnunet/val
```

## 5. Benchmark tables

```powershell
uv run --no-sync python -m minerva.evaluation.segmentation --models nnunet segresnet --part val
uv run --no-sync python -m minerva.evaluation.classification --part val --source gt
uv run --no-sync python -m minerva.evaluation.classification --part val --source nnunet
```

Tables go to `evaluation/results/`. Run the test split only once, for the final numbers (`--part test`).

## 6. Demo with both stages

```powershell
uv run --no-sync python -m minerva.demo.app
```
