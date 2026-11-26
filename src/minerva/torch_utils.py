"""Shared PyTorch helpers: device choice, mixed precision, reproducible workers."""

from __future__ import annotations

import random
import warnings

import numpy as np
import torch


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        warnings.warn("CUDA requested but unavailable; falling back to CPU", stacklevel=2)
        return torch.device("cpu")
    return torch.device(requested)


def autocast(device: torch.device, enabled: bool):
    # float16 autocast is only worthwhile (and only well supported) on CUDA.
    return torch.autocast(
        device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda"
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
