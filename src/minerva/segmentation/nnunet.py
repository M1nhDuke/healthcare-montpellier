"""nnU-Net v2 integration: export our training split to nnU-Net's raw format, and run inference.

Usage:
  python -m minerva.segmentation.nnunet export --profile laptop [--link symlink]
  python -m minerva.segmentation.nnunet predict --profile laptop --part val
Requires the nnUNet_raw / nnUNet_preprocessed / nnUNet_results environment variables.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path

from minerva.data.catalog import load_catalog, load_profile, load_yaml
from minerva.data.index import CaseRecord
from minerva.pipeline.schema import Inputs, Provenance
from minerva.pipeline.schema import Sequence as MriSequence

# nnU-Net channel index for each sequence; must match between export and inference.
CHANNELS: tuple[MriSequence, ...] = (
    MriSequence.T1N,
    MriSequence.T1C,
    MriSequence.T2W,
    MriSequence.T2F,
)


def dataset_dir(raw_root: Path, dataset_id: int, name: str) -> Path:
    return raw_root / f"Dataset{dataset_id:03d}_{name}"


def _place(src: Path, dst: Path, link: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if link == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def export_training_set(
    records: Iterable[CaseRecord],
    train_ids: Sequence[str],
    labels: dict[str, int],
    out_dir: Path,
    link: str = "copy",
) -> int:
    """Write imagesTr/labelsTr/dataset.json for the *train* part only.

    nnU-Net runs its own 5-fold cross-validation inside train; our val part stays untouched
    for comparing nnU-Net with SegResNet, and test stays frozen (docs/adr/0001).
    """
    wanted = set(train_ids)
    exported = 0
    for record in records:
        if record.case_id not in wanted:
            continue
        case_dir = Path(record.directory)
        for channel, sequence in enumerate(CHANNELS):
            _place(
                case_dir / f"{record.case_id}-{sequence.value}.nii.gz",
                out_dir / "imagesTr" / f"{record.case_id}_{channel:04d}.nii.gz",
                link,
            )
        _place(
            case_dir / f"{record.case_id}-seg.nii.gz",
            out_dir / "labelsTr" / f"{record.case_id}.nii.gz",
            link,
        )
        exported += 1

    if exported != len(wanted):
        raise ValueError(f"{len(wanted) - exported} train cases are missing from the index")
    dataset = {
        "channel_names": {str(i): s.value for i, s in enumerate(CHANNELS)},
        "labels": {"background": 0, **labels},
        "numTraining": exported,
        "file_ending": ".nii.gz",
    }
    (out_dir / "dataset.json").write_text(json.dumps(dataset, indent=2))
    return exported


class NnUNetSegmenter:
    """Runs ``nnUNetv2_predict``; with several folds nnU-Net ensembles them."""

    def __init__(
        self,
        dataset_id: int,
        configuration: str = "3d_fullres",
        folds=(0,),
        trainer: str = "nnUNetTrainer",
    ):
        self.dataset_id = dataset_id
        self.configuration = configuration
        self.folds = tuple(str(f) for f in folds)
        self.trainer = trainer
        self.provenance = Provenance(
            model=f"nnunetv2-{configuration}",
            version=f"Dataset{dataset_id:03d}-{trainer}-folds{'+'.join(self.folds)}",
        )

    def command(self, input_dir: Path, output_dir: Path) -> list[str]:
        return [
            "nnUNetv2_predict",
            "-i", str(input_dir),
            "-o", str(output_dir),
            "-d", str(self.dataset_id),
            "-c", self.configuration,
            "-tr", self.trainer,
            "-f", *self.folds,
        ]  # fmt: skip

    def stage(self, case_id: str, inputs: Inputs, input_dir: Path) -> None:
        for channel, sequence in enumerate(CHANNELS):
            _place(
                inputs.sequences[sequence], input_dir / f"{case_id}_{channel:04d}.nii.gz", "copy"
            )

    def predict_many(self, cases: Iterable[tuple[str, Inputs]], work_dir: Path) -> Path:
        """Stage every case into one folder and run nnU-Net once (much faster than per case)."""
        input_dir, output_dir = work_dir / "nnunet_in", work_dir / "nnunet_out"
        for case_id, inputs in cases:
            self.stage(case_id, inputs, input_dir)
        subprocess.run(self.command(input_dir, output_dir), check=True, env=os.environ.copy())
        return output_dir

    def __call__(self, case_id: str, inputs: Inputs, work_dir: Path) -> Path:
        return self.predict_many([(case_id, inputs)], work_dir) / f"{case_id}.nii.gz"


def main() -> None:
    parser = argparse.ArgumentParser(description="nnU-Net integration")
    parser.add_argument("action", choices=["export", "predict"])
    parser.add_argument("--profile", default="laptop")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--seg-config", default="configs/segmentation.yaml")
    parser.add_argument("--link", choices=["copy", "symlink"], default="copy")
    parser.add_argument("--part", default="val", choices=["val", "test"])
    args = parser.parse_args()
    data_cfg, seg_cfg = load_yaml(args.data_config), load_yaml(args.seg_config)
    profile = load_profile(args.profile)
    catalog = load_catalog(data_cfg)
    nn = seg_cfg["nnunet"]

    if args.action == "export":
        raw_root = os.environ.get("nnUNet_raw")
        if not raw_root:
            raise SystemExit("set the nnUNet_raw environment variable first")
        train_ids = catalog.ids("train", profile["max_train_cases"])
        out_dir = dataset_dir(Path(raw_root), nn["dataset_id"], nn["name"])
        n = export_training_set(
            catalog.records.values(), train_ids, data_cfg["labels"], out_dir, args.link
        )
        print(f"exported {n} train cases -> {out_dir}")
        return

    segmenter = NnUNetSegmenter(
        nn["dataset_id"], nn["configuration"], profile["nnunet"]["folds"],
        profile["nnunet"]["trainer"],
    )  # fmt: skip
    ids = catalog.ids(args.part)
    work_dir = Path("outputs/predictions/nnunet") / f"{args.part}_work"
    output_dir = segmenter.predict_many(((i, catalog.inputs(i)) for i in ids), work_dir)
    final_dir = Path("outputs/predictions/nnunet") / args.part
    final_dir.mkdir(parents=True, exist_ok=True)
    for case_id in ids:
        shutil.move(output_dir / f"{case_id}.nii.gz", final_dir / f"{case_id}.nii.gz")
    shutil.rmtree(work_dir)
    (final_dir / "provenance.json").write_text(
        json.dumps(segmenter.provenance.model_dump(mode="json"))
    )
    print(f"predicted {len(ids)} cases -> {final_dir}")


if __name__ == "__main__":
    main()
