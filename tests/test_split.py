import pytest

from minerva.data.index import CaseRecord
from minerva.data.split import make_split

FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}


def _records(prefix: str, tumour_type: str, n_patients: int, timepoints: int = 1):
    return [
        CaseRecord(
            case_id=f"{prefix}-{p:05d}-{t:03d}",
            patient_id=f"{prefix}-{p:05d}",
            tumour_type=tumour_type,
            directory="unused",
            has_seg=True,
        )
        for p in range(n_patients)
        for t in range(timepoints)
    ]


@pytest.fixture
def records():
    return (
        _records("BraTS-GLI", "glioma", 40, timepoints=2)
        + _records("BraTS-MEN", "meningioma", 20)
        + _records("BraTS-MET", "metastasis", 20)
    )


def test_split_is_a_partition_without_patient_leakage(records):
    split = make_split(records, FRACTIONS, seed=0)

    all_ids = [i for ids in split.values() for i in ids]
    assert sorted(all_ids) == sorted(r.case_id for r in records)
    patient_part = {}
    for part, ids in split.items():
        for case_id in ids:
            patient = case_id.rsplit("-", 1)[0]
            assert patient_part.setdefault(patient, part) == part


def test_split_is_stratified_and_deterministic(records):
    split = make_split(records, FRACTIONS, seed=0)

    for prefix in ("BraTS-MEN", "BraTS-MET"):
        assert sum(i.startswith(prefix) for i in split["test"]) == 3
    assert split == make_split(records, FRACTIONS, seed=0)
    assert split != make_split(records, FRACTIONS, seed=1)


def test_split_skips_unlabelled_cases(records):
    unlabelled = CaseRecord("BraTS-MET-09999-000", "BraTS-MET-09999", "metastasis", "x", False)
    split = make_split(records + [unlabelled], FRACTIONS, seed=0)
    assert all(unlabelled.case_id not in ids for ids in split.values())


def test_split_rejects_bad_fractions(records):
    with pytest.raises(ValueError):
        make_split(records, {"train": 0.8, "val": 0.1, "test": 0.2}, seed=0)
