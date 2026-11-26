import json

import pytest
from conftest import LABELS, SEQUENCES, SUBSETS, write_case

from minerva.data.index import scan
from minerva.pipeline.run import inputs_from_case_dir
from minerva.segmentation.nnunet import NnUNetSegmenter, export_training_set


def test_export_writes_nnunet_layout_for_train_only(raw_root, tmp_path):
    write_case(raw_root, "BraTS-GLI-00001-000")
    write_case(raw_root, "BraTS-MEN-00002-000")
    records, _ = scan(raw_root, SUBSETS, SEQUENCES, "seg")
    out = tmp_path / "Dataset501_Test"

    n = export_training_set(records, ["BraTS-GLI-00001-000"], LABELS, out)

    assert n == 1
    assert sorted(p.name for p in (out / "imagesTr").iterdir()) == [
        f"BraTS-GLI-00001-000_{c:04d}.nii.gz" for c in range(4)
    ]
    assert [p.name for p in (out / "labelsTr").iterdir()] == ["BraTS-GLI-00001-000.nii.gz"]
    dataset = json.loads((out / "dataset.json").read_text())
    assert dataset["channel_names"] == {"0": "t1n", "1": "t1c", "2": "t2w", "3": "t2f"}
    assert dataset["labels"] == {"background": 0, **LABELS}
    assert dataset["numTraining"] == 1


def test_export_fails_when_train_cases_are_missing(raw_root, tmp_path):
    write_case(raw_root, "BraTS-GLI-00001-000")
    records, _ = scan(raw_root, SUBSETS, SEQUENCES, "seg")
    with pytest.raises(ValueError, match="missing"):
        export_training_set(
            records, ["BraTS-GLI-00001-000", "BraTS-GLI-09999-000"], LABELS, tmp_path
        )


def test_segmenter_stages_channels_and_builds_command(raw_root, tmp_path):
    case_id, inputs = inputs_from_case_dir(write_case(raw_root, "BraTS-GLI-00001-000"))
    segmenter = NnUNetSegmenter(501, folds=[0, 1])

    segmenter.stage(case_id, inputs, tmp_path / "in")

    assert len(list((tmp_path / "in").iterdir())) == 4
    command = segmenter.command(tmp_path / "in", tmp_path / "out")
    assert command[0] == "nnUNetv2_predict"
    assert command[command.index("-f") + 1 :] == ["0", "1"]
    assert segmenter.provenance.version == "Dataset501-nnUNetTrainer-folds0+1"
    assert command[command.index("-tr") + 1] == "nnUNetTrainer"
