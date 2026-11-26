"""Thin experiment-tracking wrapper: Weights & Biases when enabled, otherwise a JSONL log.

Set WANDB_MODE=offline on machines without internet and `wandb sync` later (docs/adr/0006).
"""

from __future__ import annotations

import json
from pathlib import Path


class Tracker:
    def __init__(self, run_dir: Path, name: str, config: dict, enabled: bool, project: str):
        self.log_path = Path(run_dir) / "metrics.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._run = None
        if enabled:
            import wandb

            self._run = wandb.init(project=project, name=name, config=config, dir=str(run_dir))

    def log(self, metrics: dict, step: int) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **metrics}) + "\n")
        if self._run is not None:
            self._run.log(metrics, step=step)

    def finish(self) -> None:
        if self._run is not None:
            self._run.finish()
