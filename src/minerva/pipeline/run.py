"""Run one case end to end: segment -> lesions -> findings -> validated French report.

Usage: python -m minerva.pipeline.run CASE_DIR [--out outputs/cases]
CASE_DIR is a BraTS-format folder (<case_id>-t1n.nii.gz, ...).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import nibabel as nib
import numpy as np
from omegaconf import OmegaConf

from minerva.detection.lesions import extract_lesions
from minerva.pipeline.schema import (
    CaseFindings,
    Classification,
    Inputs,
    Provenance,
    Segmentation,
    Sequence,
)
from minerva.reporting.final import FinalReport, Rephraser, finalise_report
from minerva.reporting.template import ReportSettings


class Segmenter(Protocol):
    provenance: Provenance

    def __call__(self, case_id: str, inputs: Inputs, work_dir: Path) -> Path:
        """Segment the case and return the path of a label mask on the input grid."""
        ...


class Classifier(Protocol):
    def __call__(self, case_id: str, inputs: Inputs, mask_path: Path) -> Classification: ...


@dataclass(frozen=True)
class CaseResult:
    findings: CaseFindings
    final: FinalReport
    findings_path: Path
    report_path: Path


def inputs_from_case_dir(case_dir: Path) -> tuple[str, Inputs]:
    case_id = case_dir.name
    sequences = {s: case_dir / f"{case_id}-{s.value}.nii.gz" for s in Sequence}
    missing = [p.name for p in sequences.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{case_dir}: missing {missing}")
    return case_id, Inputs(sequences=sequences)


def load_mask(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    image = nib.load(path)
    mask = np.rint(np.asarray(image.dataobj)).astype(np.int16)
    spacing = tuple(float(z) for z in image.header.get_zooms()[:3])
    return mask, spacing


def run_case(
    case_id: str,
    inputs: Inputs,
    segmenter: Segmenter,
    work_dir: Path,
    labels: dict[str, int],
    min_lesion_ml: float = 0.0,
    settings: ReportSettings | None = None,
    classifier: Classifier | None = None,
    rephrase: Rephraser | None = None,
) -> CaseResult:
    work_dir.mkdir(parents=True, exist_ok=True)
    mask_path = segmenter(case_id, inputs, work_dir)
    mask, spacing = load_mask(mask_path)
    lesions, total = extract_lesions(mask, spacing, labels, min_lesion_ml)

    findings = CaseFindings(
        case_id=case_id,
        inputs=inputs,
        segmentation=Segmentation(
            provenance=segmenter.provenance, mask_path=mask_path, lesions=lesions, total=total
        ),
        # No lesion means nothing to classify; the report then says so instead.
        classification=classifier(case_id, inputs, mask_path) if classifier and lesions else None,
    )
    final = finalise_report(findings, settings, rephrase)

    findings_path, report_path = work_dir / "findings.json", work_dir / "report.txt"
    findings_path.write_text(findings.model_dump_json(indent=2), encoding="utf-8")
    report_path.write_text(final.text, encoding="utf-8")
    (work_dir / "report_validation.json").write_text(json.dumps(final.summary(), indent=2))
    return CaseResult(findings, final, findings_path, report_path)


def report_settings(nlp_cfg: dict) -> ReportSettings:
    return ReportSettings(**nlp_cfg.get("report", {}))


def main() -> None:
    from minerva.pipeline.factory import build_classifier, build_segmenter

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/cases"))
    parser.add_argument("--profile", default="laptop")
    parser.add_argument("--segmenter", choices=["nnunet", "segresnet"], default=None)
    parser.add_argument("--classifier", choices=["cnn", "radiomics", "none"], default=None)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--seg-config", default="configs/segmentation.yaml")
    parser.add_argument("--cls-config", default="configs/classification.yaml")
    parser.add_argument("--nlp-config", default="configs/nlp.yaml")
    args = parser.parse_args()
    data_cfg, seg_cfg, cls_cfg, nlp_cfg = (
        OmegaConf.to_container(OmegaConf.load(p), resolve=True)
        for p in (args.data_config, args.seg_config, args.cls_config, args.nlp_config)
    )
    profile = OmegaConf.to_container(OmegaConf.load(f"configs/{args.profile}.yaml"), resolve=True)

    case_id, inputs = inputs_from_case_dir(args.case_dir)
    result = run_case(
        case_id,
        inputs,
        build_segmenter(seg_cfg, profile, args.segmenter),
        args.out / case_id,
        data_cfg["labels"],
        seg_cfg["min_lesion_ml"],
        report_settings(nlp_cfg),
        build_classifier(cls_cfg, profile, data_cfg["labels"], args.classifier),
    )
    print(result.final.text)
    print(f"-> {result.findings_path}, {result.report_path}")


if __name__ == "__main__":
    main()
