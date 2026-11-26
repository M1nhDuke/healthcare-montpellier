"""Find BraTS 2023 case folders, check they are complete, and check header consistency.

Usage: python -m minerva.data.index [--config configs/data.yaml] [--check-headers]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from omegaconf import OmegaConf


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    patient_id: str
    tumour_type: str
    directory: str
    has_seg: bool


def _case_pattern(prefixes: list[str]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(p) for p in prefixes)
    return re.compile(rf"^(?P<patient>(?:{alternatives})-\d{{5}})-\d{{3}}$")


def scan(
    raw_root: Path, subsets: dict[str, str], sequences: list[str], seg_suffix: str
) -> tuple[list[CaseRecord], list[str]]:
    """Return complete cases sorted by id, and a list of problems found."""
    pattern = _case_pattern(list(subsets))
    records: dict[str, CaseRecord] = {}
    problems: list[str] = []

    for directory in sorted(p for p in raw_root.rglob("*") if p.is_dir()):
        match = pattern.match(directory.name)
        if not match:
            continue
        case_id = directory.name
        missing = [s for s in sequences if not (directory / f"{case_id}-{s}.nii.gz").is_file()]
        if missing:
            problems.append(f"{case_id}: missing sequences {missing}")
            continue
        if case_id in records:
            problems.append(
                f"{case_id}: duplicate folder {directory} (kept {records[case_id].directory})"
            )
            continue
        prefix = case_id.rsplit("-", 2)[0]
        records[case_id] = CaseRecord(
            case_id=case_id,
            patient_id=match["patient"],
            tumour_type=subsets[prefix],
            directory=directory.as_posix(),
            has_seg=(directory / f"{case_id}-{seg_suffix}.nii.gz").is_file(),
        )

    return [records[k] for k in sorted(records)], problems


def check_headers(
    records: list[CaseRecord], sequences: list[str], seg_suffix: str
) -> tuple[dict[str, dict[str, list]], list[str]]:
    """Check every file of a case shares shape and affine; summarise shapes/spacings per subset.

    Answers the M0 question in docs/adr/0001: is preprocessing identical across subsets?
    """
    summary: dict[str, dict[str, set]] = defaultdict(lambda: {"shapes": set(), "spacings": set()})
    problems: list[str] = []

    for record in records:
        suffixes = sequences + ([seg_suffix] if record.has_seg else [])
        images = [
            nib.load(Path(record.directory) / f"{record.case_id}-{s}.nii.gz") for s in suffixes
        ]
        reference = images[0]
        for suffix, image in zip(suffixes[1:], images[1:], strict=True):
            if image.shape != reference.shape or not np.allclose(image.affine, reference.affine):
                problems.append(f"{record.case_id}: {suffix} grid differs from {suffixes[0]}")
        spacing = tuple(round(float(z), 3) for z in reference.header.get_zooms()[:3])
        summary[record.tumour_type]["shapes"].add(tuple(reference.shape))
        summary[record.tumour_type]["spacings"].add(spacing)

    as_lists = {t: {k: sorted(v) for k, v in s.items()} for t, s in summary.items()}
    distinct_shapes = {shape for s in summary.values() for shape in s["shapes"]}
    distinct_spacings = {sp for s in summary.values() for sp in s["spacings"]}
    if len(distinct_shapes) > 1 or len(distinct_spacings) > 1:
        problems.append(
            f"subsets are not on one grid: shapes={sorted(distinct_shapes)}, "
            f"spacings={sorted(distinct_spacings)}"
        )
    return as_lists, problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--check-headers", action="store_true")
    args = parser.parse_args()
    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)

    records, problems = scan(
        Path(cfg["raw_root"]), cfg["subsets"], cfg["sequences"], cfg["seg_suffix"]
    )
    index_path = Path(cfg["index_path"])
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps([asdict(r) for r in records], indent=2))

    counts: dict[str, int] = defaultdict(int)
    for r in records:
        counts[r.tumour_type] += 1
    print(f"indexed {len(records)} cases -> {index_path}: {dict(counts)}")

    if args.check_headers:
        summary, header_problems = check_headers(records, cfg["sequences"], cfg["seg_suffix"])
        problems += header_problems
        print(json.dumps(summary, indent=2))

    for p in problems:
        print(f"PROBLEM: {p}")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
