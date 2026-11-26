"""Case-findings schema: the contract every module reads and writes (docs/adr/0003).

Stages fill their section progressively; a section left as ``None`` means the stage has not run.
The report template and validator only ever consume this structure.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Sequence(str, Enum):
    T1N = "t1n"  # native T1
    T1C = "t1c"  # post-contrast T1
    T2W = "t2w"
    T2F = "t2f"  # FLAIR


class TumourType(str, Enum):
    GLIOMA = "glioma"
    MENINGIOMA = "meningioma"
    METASTASIS = "metastasis"


class Hemisphere(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    BILATERAL = "bilateral"


class Provenance(_Strict):
    model: str
    version: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Inputs(_Strict):
    sequences: dict[Sequence, Path]

    @field_validator("sequences")
    @classmethod
    def _all_sequences(cls, v: dict[Sequence, Path]) -> dict[Sequence, Path]:
        missing = set(Sequence) - set(v)
        if missing:
            raise ValueError(f"missing sequences: {sorted(s.value for s in missing)}")
        return v


class Volumes(_Strict):
    """Sub-region volumes in millilitres (BraTS 2023 labels: NETC, SNFH, ET)."""

    necrosis_ml: float = Field(ge=0)
    oedema_ml: float = Field(ge=0)
    enhancing_ml: float = Field(ge=0)

    @property
    def tumour_core_ml(self) -> float:
        return self.necrosis_ml + self.enhancing_ml

    @property
    def whole_tumour_ml(self) -> float:
        return self.necrosis_ml + self.oedema_ml + self.enhancing_ml


class Location(_Strict):
    hemisphere: Hemisphere
    lobes: dict[str, float] = Field(description="Lobe name -> fraction of lesion volume in it")
    crosses_midline: bool
    ventricular_contact: bool

    @field_validator("lobes")
    @classmethod
    def _fractions(cls, v: dict[str, float]) -> dict[str, float]:
        if any(not 0 <= f <= 1 for f in v.values()):
            raise ValueError("lobe fractions must lie in [0, 1]")
        if sum(v.values()) > 1 + 1e-6:
            raise ValueError("lobe fractions sum to more than 1")
        return v


class Lesion(_Strict):
    index: int = Field(ge=0, description="0 is the largest lesion")
    volumes: Volumes
    bbox_voxels: tuple[tuple[int, int, int], tuple[int, int, int]] = Field(
        description="(min corner, max corner), inclusive, in input voxel indices"
    )
    max_diameter_mm: float = Field(ge=0)
    location: Location | None = None


class Segmentation(_Strict):
    provenance: Provenance
    mask_path: Path
    lesions: list[Lesion]
    total: Volumes
    uncertainty: float | None = Field(
        default=None, ge=0, description="Mean voxel variance across ensemble folds"
    )
    uncertainty_map_path: Path | None = None

    @model_validator(mode="after")
    def _lesions_ordered(self) -> Segmentation:
        if [lesion.index for lesion in self.lesions] != list(range(len(self.lesions))):
            raise ValueError("lesion indices must be 0..n-1 in order")
        return self

    @property
    def multifocal(self) -> bool:
        return len(self.lesions) > 1


class Classification(_Strict):
    provenance: Provenance
    probabilities: dict[TumourType, float]

    @field_validator("probabilities")
    @classmethod
    def _distribution(cls, v: dict[TumourType, float]) -> dict[TumourType, float]:
        if set(v) != set(TumourType):
            raise ValueError("probabilities must cover every tumour type")
        if any(not 0 <= p <= 1 for p in v.values()):
            raise ValueError("probabilities must lie in [0, 1]")
        if not math.isclose(sum(v.values()), 1.0, abs_tol=1e-3):
            raise ValueError("probabilities must sum to 1")
        return v

    @property
    def predicted(self) -> TumourType:
        return max(self.probabilities, key=self.probabilities.__getitem__)

    @property
    def confidence(self) -> float:
        return self.probabilities[self.predicted]


class CaseFindings(_Strict):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    case_id: str
    inputs: Inputs
    segmentation: Segmentation | None = None
    classification: Classification | None = None
