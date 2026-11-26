"""One place to resolve configs, the frozen split and per-case file paths for M2 scripts."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

from minerva.data.index import CaseRecord
from minerva.pipeline.schema import Inputs, Sequence


def load_yaml(path: str | Path) -> dict:
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def load_profile(name: str) -> dict:
    """Hardware profile: configs/laptop.yaml or configs/hpc.yaml."""
    return load_yaml(Path("configs") / f"{name}.yaml")


@dataclass(frozen=True)
class Catalog:
    records: dict[str, CaseRecord]
    split: dict[str, list[str]]
    seg_suffix: str = "seg"

    def ids(self, part: str, limit: int | None = None, seed: int = 0) -> list[str]:
        """Case ids of a split part; with ``limit``, a seeded subset that keeps type proportions."""
        ids = list(self.split[part])
        if limit is None or limit >= len(ids):
            return ids
        by_type: dict[str, list[str]] = defaultdict(list)
        for case_id in ids:
            by_type[self.label(case_id)].append(case_id)
        rng = random.Random(seed)
        chosen = []
        for tumour_type in sorted(by_type):
            group = sorted(by_type[tumour_type])
            k = max(1, round(limit * len(group) / len(ids)))
            chosen += rng.sample(group, min(k, len(group)))
        return sorted(chosen)

    def label(self, case_id: str) -> str:
        return self.records[case_id].tumour_type

    def inputs(self, case_id: str) -> Inputs:
        directory = Path(self.records[case_id].directory)
        return Inputs(sequences={s: directory / f"{case_id}-{s.value}.nii.gz" for s in Sequence})

    def seg_path(self, case_id: str) -> Path:
        return Path(self.records[case_id].directory) / f"{case_id}-{self.seg_suffix}.nii.gz"


def load_catalog(data_cfg: dict) -> Catalog:
    records = [CaseRecord(**r) for r in json.loads(Path(data_cfg["index_path"]).read_text())]
    split = json.loads(Path(data_cfg["split_path"]).read_text())
    return Catalog(
        records={r.case_id: r for r in records},
        split={part: split[part] for part in ("train", "val", "test")},
        seg_suffix=data_cfg["seg_suffix"],
    )
