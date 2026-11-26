from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from minerva.pipeline.schema import (
    CaseFindings,
    Classification,
    Inputs,
    Lesion,
    Location,
    Provenance,
    Segmentation,
    Sequence,
    Volumes,
)

SEQUENCES = ["t1n", "t1c", "t2w", "t2f"]
SUBSETS = {"BraTS-GLI": "glioma", "BraTS-MEN": "meningioma", "BraTS-MET": "metastasis"}
LABELS = {"necrosis": 1, "oedema": 2, "enhancing": 3}


def write_case(root: Path, case_id: str, shape=(4, 4, 4), with_seg=True, skip=()) -> Path:
    directory = root / case_id
    directory.mkdir(parents=True)
    suffixes = SEQUENCES + (["seg"] if with_seg else [])
    for suffix in suffixes:
        if suffix in skip:
            continue
        image = nib.Nifti1Image(np.zeros(shape, dtype=np.float32), affine=np.eye(4))
        nib.save(image, directory / f"{case_id}-{suffix}.nii.gz")
    return directory


def synthetic_mask() -> np.ndarray:
    """32x32x16 mask, 1 mm voxels: a layered 8^3 lesion, a 2^3 lesion, and one noise voxel."""
    mask = np.zeros((32, 32, 16), dtype=np.int16)
    mask[2:10, 2:10, 2:10] = LABELS["oedema"]  # 512 voxels in total
    mask[4:8, 4:8, 4:8] = LABELS["enhancing"]  # 64
    mask[5:7, 5:7, 5:7] = LABELS["necrosis"]  # 8
    mask[20:22, 20:22, 10:12] = LABELS["enhancing"]  # 8
    mask[30, 30, 15] = LABELS["oedema"]  # noise, 0.001 mL
    return mask


def write_synthetic_case(root: Path, case_id: str = "BraTS-GLI-00007-000") -> Path:
    directory = root / case_id
    directory.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for suffix in SEQUENCES:
        volume = rng.uniform(100, 200, size=(32, 32, 16)).astype(np.float32)
        nib.save(nib.Nifti1Image(volume, np.eye(4)), directory / f"{case_id}-{suffix}.nii.gz")
    nib.save(nib.Nifti1Image(synthetic_mask(), np.eye(4)), directory / f"{case_id}-seg.nii.gz")
    return directory


class FakeSegmenter:
    """Stands in for nnU-Net: returns the case's ground-truth mask."""

    provenance = Provenance(model="fake-segmenter", version="test")

    def __call__(self, case_id: str, inputs: Inputs, work_dir: Path) -> Path:
        return inputs.sequences[Sequence.T1N].parent / f"{case_id}-seg.nii.gz"


@pytest.fixture
def raw_root(tmp_path: Path) -> Path:
    return tmp_path / "raw"


SYNTHETIC_SPLIT = {
    "train": ["BraTS-GLI-00001-000", "BraTS-MEN-00001-000", "BraTS-MET-00001-000"],
    "val": ["BraTS-GLI-00002-000", "BraTS-MEN-00002-000", "BraTS-MET-00002-000"],
    "test": [],
}


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> dict:
    """Six synthetic cases with an index and frozen split; returns a data config for them."""
    import json

    from minerva.data.index import scan

    raw = tmp_path / "raw"
    for case_id in SYNTHETIC_SPLIT["train"] + SYNTHETIC_SPLIT["val"]:
        write_synthetic_case(raw, case_id)
    records, problems = scan(raw, SUBSETS, SEQUENCES, "seg")
    assert not problems
    index_path, split_path = tmp_path / "index.json", tmp_path / "split.json"
    index_path.write_text(json.dumps([r.__dict__ for r in records]))
    split_path.write_text(json.dumps(SYNTHETIC_SPLIT))
    return {
        "index_path": str(index_path),
        "split_path": str(split_path),
        "seg_suffix": "seg",
        "labels": LABELS,
    }


def tiny_profile(cache_dir: Path) -> dict:
    """A CPU-only hardware profile small enough for unit tests."""
    return {
        "device": "cpu",
        "amp": False,
        "num_workers": 0,
        "max_train_cases": None,
        "cache_dir": str(cache_dir),
        "segresnet": {
            "patch_size": [16, 16, 16], "batch_size": 2, "init_filters": 8, "epochs": 2,
            "iterations_per_epoch": 2, "lr": 1e-3, "val_every": 1, "val_cases": 2,
            "sw_batch_size": 2,
        },
        "cnn": {"crop_size": [16, 16, 16], "batch_size": 2, "epochs": 2, "lr": 1e-3},
        "tracking": {"enabled": False, "project": "test"},
    }  # fmt: skip


# Report fixtures shared by the template, validator and corruption tests.
REPORT_PROV = Provenance(model="nnunetv2-3d_fullres", version="test")
LESION_LEFT_FRONTAL = Lesion(
    index=0,
    volumes=Volumes(necrosis_ml=3.25, oedema_ml=20.0, enhancing_ml=5.5),
    bbox_voxels=((10, 10, 10), (40, 40, 40)),
    max_diameter_mm=37.6,
    location=Location(
        hemisphere="left",
        lobes={"frontal": 0.62, "parietal": 0.3},
        crosses_midline=False,
        ventricular_contact=True,
    ),
)
LESION_UNLOCATED = Lesion(
    index=1,
    volumes=Volumes(necrosis_ml=0, oedema_ml=1.0, enhancing_ml=0.5),
    bbox_voxels=((60, 60, 60), (70, 70, 70)),
    max_diameter_mm=12.2,
)
LESION_RIGHT_TEMPORAL = Lesion(
    index=0,
    volumes=Volumes(necrosis_ml=1.2, oedema_ml=9.4, enhancing_ml=2.75),
    bbox_voxels=((20, 20, 20), (45, 45, 45)),
    max_diameter_mm=31.0,
    location=Location(
        hemisphere="right",
        lobes={"temporal": 0.8},
        crosses_midline=True,
        ventricular_contact=False,
    ),
)
CONFIDENT = {"glioma": 0.1, "meningioma": 0.05, "metastasis": 0.85}
UNSURE = {"glioma": 0.45, "meningioma": 0.15, "metastasis": 0.4}


def make_findings(lesions, probabilities=None, uncertainty=None) -> CaseFindings:
    total = Volumes(
        necrosis_ml=sum(lesion.volumes.necrosis_ml for lesion in lesions),
        oedema_ml=sum(lesion.volumes.oedema_ml for lesion in lesions),
        enhancing_ml=sum(lesion.volumes.enhancing_ml for lesion in lesions),
    )
    return CaseFindings(
        case_id="BraTS-MET-00001-000",
        inputs={"sequences": {s: f"{s.value}.nii.gz" for s in Sequence}},
        segmentation=Segmentation(
            provenance=REPORT_PROV,
            mask_path="mask.nii.gz",
            lesions=lesions,
            total=total,
            uncertainty=uncertainty,
        ),
        classification=None
        if probabilities is None
        else Classification(provenance=REPORT_PROV, probabilities=probabilities),
    )
