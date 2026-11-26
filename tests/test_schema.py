import pytest
from pydantic import ValidationError

from minerva.pipeline.schema import (
    CaseFindings,
    Classification,
    Lesion,
    Location,
    Provenance,
    Segmentation,
    Sequence,
    TumourType,
    Volumes,
)

PROV = Provenance(model="nnunet-3d_fullres", version="test")


def _inputs():
    return {"sequences": {s: f"case-{s.value}.nii.gz" for s in Sequence}}


def _lesion(index: int, ml: float) -> Lesion:
    return Lesion(
        index=index,
        volumes=Volumes(necrosis_ml=ml, oedema_ml=2 * ml, enhancing_ml=ml),
        bbox_voxels=((0, 0, 0), (9, 9, 9)),
        max_diameter_mm=10.0,
    )


def _classification(p_glioma: float = 0.8) -> Classification:
    rest = (1 - p_glioma) / 2
    return Classification(
        provenance=PROV,
        probabilities={
            TumourType.GLIOMA: p_glioma,
            TumourType.MENINGIOMA: rest,
            TumourType.METASTASIS: rest,
        },
    )


def test_full_case_round_trips_through_json():
    case = CaseFindings(
        case_id="BraTS-GLI-00001-000",
        inputs=_inputs(),
        segmentation=Segmentation(
            provenance=PROV,
            mask_path="mask.nii.gz",
            lesions=[_lesion(0, 5.0), _lesion(1, 1.0)],
            total=Volumes(necrosis_ml=6, oedema_ml=12, enhancing_ml=6),
            uncertainty=0.02,
        ),
        classification=_classification(),
    )

    restored = CaseFindings.model_validate_json(case.model_dump_json())

    assert restored == case
    assert restored.segmentation.multifocal
    assert restored.segmentation.total.whole_tumour_ml == 24
    assert restored.classification.predicted is TumourType.GLIOMA
    assert restored.classification.confidence == pytest.approx(0.8)


def test_stage_sections_are_optional():
    case = CaseFindings(case_id="c", inputs=_inputs())
    assert case.segmentation is None and case.classification is None


@pytest.mark.parametrize(
    "build",
    [
        lambda: CaseFindings(case_id="c", inputs={"sequences": {Sequence.T1N: "a.nii.gz"}}),
        lambda: CaseFindings(case_id="c", inputs=_inputs(), unexpected="field"),
        lambda: Volumes(necrosis_ml=-1, oedema_ml=0, enhancing_ml=0),
        lambda: Classification(
            provenance=PROV, probabilities={"glioma": 0.9, "meningioma": 0.2, "metastasis": 0}
        ),
        lambda: Classification(provenance=PROV, probabilities={"glioma": 1.0}),
        lambda: Location(
            hemisphere="left",
            lobes={"frontal": 0.7, "parietal": 0.6},
            crosses_midline=False,
            ventricular_contact=False,
        ),
        lambda: Segmentation(
            provenance=PROV,
            mask_path="m.nii.gz",
            lesions=[_lesion(1, 1.0)],
            total=Volumes(necrosis_ml=1, oedema_ml=2, enhancing_ml=1),
        ),
    ],
    ids=[
        "missing-sequences",
        "extra-field",
        "negative-volume",
        "probabilities-not-normalised",
        "probabilities-missing-type",
        "lobe-fractions-over-one",
        "lesion-index-gap",
    ],
)
def test_invalid_findings_are_rejected(build):
    with pytest.raises(ValidationError):
        build()
