from conftest import SEQUENCES, SUBSETS, write_case

from minerva.data.index import check_headers, scan


def test_scan_finds_nested_cases_and_labels_them(raw_root):
    write_case(raw_root / "gli" / "train", "BraTS-GLI-00001-000")
    write_case(raw_root / "met", "BraTS-MET-00002-001", with_seg=False)
    (raw_root / "notes").mkdir()

    records, problems = scan(raw_root, SUBSETS, SEQUENCES, "seg")

    assert problems == []
    assert [(r.case_id, r.patient_id, r.tumour_type, r.has_seg) for r in records] == [
        ("BraTS-GLI-00001-000", "BraTS-GLI-00001", "glioma", True),
        ("BraTS-MET-00002-001", "BraTS-MET-00002", "metastasis", False),
    ]


def test_scan_reports_incomplete_and_duplicate_cases(raw_root):
    write_case(raw_root, "BraTS-MEN-00003-000", skip={"t2f"})
    write_case(raw_root / "a", "BraTS-GLI-00004-000")
    write_case(raw_root / "b", "BraTS-GLI-00004-000")

    records, problems = scan(raw_root, SUBSETS, SEQUENCES, "seg")

    assert [r.case_id for r in records] == ["BraTS-GLI-00004-000"]
    assert any("BraTS-MEN-00003-000: missing sequences ['t2f']" in p for p in problems)
    assert any("duplicate" in p for p in problems)


def test_check_headers_flags_subsets_on_different_grids(raw_root):
    write_case(raw_root, "BraTS-GLI-00001-000", shape=(4, 4, 4))
    write_case(raw_root, "BraTS-MEN-00001-000", shape=(4, 4, 5))
    records, _ = scan(raw_root, SUBSETS, SEQUENCES, "seg")

    summary, problems = check_headers(records, SEQUENCES, "seg")

    assert summary["glioma"]["shapes"] == [(4, 4, 4)]
    assert summary["meningioma"]["shapes"] == [(4, 4, 5)]
    assert any("not on one grid" in p for p in problems)
