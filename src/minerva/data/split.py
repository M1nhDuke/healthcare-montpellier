"""Patient-level train/val/test split, stratified by tumour type, frozen once created.

Usage: python -m minerva.data.split [--config configs/data.yaml] [--force]
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from omegaconf import OmegaConf

from minerva.data.index import CaseRecord

PARTS = ("train", "val", "test")


def make_split(
    records: list[CaseRecord], fractions: dict[str, float], seed: int
) -> dict[str, list[str]]:
    """Assign every labelled case to one part; all cases of a patient land in the same part."""
    if set(fractions) != set(PARTS) or abs(sum(fractions.values()) - 1) > 1e-6:
        raise ValueError(f"fractions must cover {PARTS} and sum to 1, got {fractions}")

    cases_by_patient: dict[str, list[str]] = defaultdict(list)
    patients_by_type: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if not r.has_seg:
            continue
        cases_by_patient[r.patient_id].append(r.case_id)
        patients_by_type[r.tumour_type].add(r.patient_id)

    rng = random.Random(seed)
    split: dict[str, list[str]] = {part: [] for part in PARTS}
    for tumour_type in sorted(patients_by_type):
        patients = sorted(patients_by_type[tumour_type])
        rng.shuffle(patients)
        n_val = round(len(patients) * fractions["val"])
        n_test = round(len(patients) * fractions["test"])
        assignment = {
            "test": patients[:n_test],
            "val": patients[n_test : n_test + n_val],
            "train": patients[n_test + n_val :],
        }
        for part, part_patients in assignment.items():
            for patient in part_patients:
                split[part].extend(cases_by_patient[patient])

    return {part: sorted(ids) for part, ids in split.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--force", action="store_true", help="overwrite a frozen split")
    args = parser.parse_args()
    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)

    split_path = Path(cfg["split_path"])
    if split_path.exists() and not args.force:
        raise SystemExit(f"{split_path} exists and is frozen; pass --force only if the team agrees")

    records = [CaseRecord(**r) for r in json.loads(Path(cfg["index_path"]).read_text())]
    split = make_split(records, cfg["split"]["fractions"], cfg["split"]["seed"])
    split_path.write_text(
        json.dumps(
            {"seed": cfg["split"]["seed"], "fractions": cfg["split"]["fractions"], **split},
            indent=2,
        )
    )
    print({part: len(ids) for part, ids in split.items()}, "->", split_path)


if __name__ == "__main__":
    main()
