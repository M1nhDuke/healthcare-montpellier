"""Radiomics-style features + XGBoost: the classification baseline, and the site-shortcut probe.

Usage:
  python -m minerva.classification.radiomics train   [--features tumour|site] --profile laptop
  python -m minerva.classification.radiomics predict [--features tumour|site] --part val
      [--mask-dir outputs/predictions/nnunet/val]   # default: ground-truth masks
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight

from minerva.classification.common import (
    CLASSES,
    mask_for,
    to_classification,
    write_predictions,
)
from minerva.classification.features import site_features, tumour_features
from minerva.data.catalog import Catalog, load_catalog, load_profile, load_yaml
from minerva.data.volumes import CaseCache, PreparedCase, load_inputs, prepare
from minerva.pipeline.run import load_mask
from minerva.pipeline.schema import Classification, Inputs, Provenance

XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    eval_metric="mlogloss",
)


def features_for(kind: str, case: PreparedCase, mask: np.ndarray, labels: dict) -> dict:
    return tumour_features(case, mask, labels) if kind == "tumour" else site_features(case, mask)


def feature_table(
    kind: str, catalog: Catalog, cache: CaseCache, ids: list[str], labels: dict,
    mask_dir: Path | None, cache_csv: Path,
) -> list[dict]:  # fmt: skip
    """Feature rows for ``ids``, cached per case in a CSV so reruns are instant."""
    rows: dict[str, dict] = {}
    if cache_csv.exists():
        with cache_csv.open(encoding="utf-8") as f:
            rows = {r["case_id"]: r for r in csv.DictReader(f)}
    missing = [i for i in ids if i not in rows]
    for n, case_id in enumerate(missing, 1):
        case = cache.get(case_id, catalog.inputs(case_id), catalog.seg_path(case_id))
        rows[case_id] = {
            "case_id": case_id,
            **features_for(kind, case, mask_for(case, mask_dir), labels),
        }
        if n % 25 == 0 or n == len(missing):
            print(f"features: {n}/{len(missing)}", flush=True)
    if missing:
        columns = sorted({k for r in rows.values() for k in r} - {"case_id"})
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        with cache_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ["case_id", *columns], restval="")
            writer.writeheader()
            writer.writerows(rows.values())
    return [rows[i] for i in ids]


def to_matrix(rows: list[dict], columns: list[str]) -> np.ndarray:
    def value(row, col):
        v = row.get(col, "")
        return math.nan if v in ("", None) else float(v)

    return np.array([[value(r, c) for c in columns] for r in rows], dtype=np.float32)


class RadiomicsModel:
    def __init__(self, booster: xgb.XGBClassifier, columns: list[str], kind: str):
        self.booster, self.columns, self.kind = booster, columns, kind

    @classmethod
    def fit(cls, rows: list[dict], y: list[str], kind: str, seed: int = 0) -> RadiomicsModel:
        columns = sorted({k for r in rows for k in r} - {"case_id"})
        targets = np.array([CLASSES.index(label) for label in y])
        booster = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed)
        booster.fit(
            to_matrix(rows, columns),
            targets,
            sample_weight=compute_sample_weight("balanced", targets),
        )
        return cls(booster, columns, kind)

    def predict_proba(self, rows: list[dict]) -> np.ndarray:
        return self.booster.predict_proba(to_matrix(rows, self.columns))

    def save(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(run_dir / "model.json")
        (run_dir / "columns.json").write_text(
            json.dumps({"kind": self.kind, "columns": self.columns})
        )

    @classmethod
    def load(cls, run_dir: Path) -> RadiomicsModel:
        booster = xgb.XGBClassifier()
        booster.load_model(run_dir / "model.json")
        meta = json.loads((run_dir / "columns.json").read_text())
        return cls(booster, meta["columns"], meta["kind"])


class RadiomicsClassifier:
    """Pipeline Classifier: features from the predicted mask, then XGBoost."""

    def __init__(self, run_dir: Path, labels: dict[str, int]):
        self.model, self.labels = RadiomicsModel.load(run_dir), labels
        self.provenance = Provenance(model="radiomics-xgboost", version=Path(run_dir).name)

    def __call__(self, case_id: str, inputs: Inputs, mask_path: Path) -> Classification:
        image, reference = load_inputs(inputs)
        mask, _ = load_mask(mask_path)
        case = prepare(case_id, image, mask, reference)
        row = features_for(self.model.kind, case, case.mask, self.labels)
        return to_classification(self.model.predict_proba([row])[0], self.provenance)


def main() -> None:
    parser = argparse.ArgumentParser(description="Radiomics + XGBoost")
    parser.add_argument("action", choices=["train", "predict"])
    parser.add_argument("--features", choices=["tumour", "site"], default="tumour")
    parser.add_argument("--profile", default="laptop")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--part", default="val", choices=["val", "test"])
    parser.add_argument("--mask-dir", type=Path, default=None)
    args = parser.parse_args()
    profile, data_cfg = load_profile(args.profile), load_yaml(args.data_config)
    catalog, cache = load_catalog(data_cfg), CaseCache(profile["cache_dir"])
    name = "radiomics" if args.features == "tumour" else "site_probe"
    run_dir = Path("outputs/models") / name
    features_dir = Path("outputs/features")

    if args.action == "train":
        ids = catalog.ids("train", profile["max_train_cases"])
        rows = feature_table(args.features, catalog, cache, ids, data_cfg["labels"], None,
                             features_dir / f"{args.features}_gt.csv")  # fmt: skip
        model = RadiomicsModel.fit(rows, [catalog.label(i) for i in ids], args.features)
        model.save(run_dir)
        print(f"trained on {len(ids)} cases, {len(model.columns)} features -> {run_dir}")
        return

    source = "gt" if args.mask_dir is None else args.mask_dir.parent.name
    ids = catalog.ids(args.part)
    rows = feature_table(args.features, catalog, cache, ids, data_cfg["labels"], args.mask_dir,
                         features_dir / f"{args.features}_{source}.csv")  # fmt: skip
    out = Path("outputs/predictions") / f"cls_{name}" / f"{args.part}_{source}.csv"
    write_predictions(out, ids, RadiomicsModel.load(run_dir).predict_proba(rows))
    print(f"predicted {len(ids)} cases -> {out}")


if __name__ == "__main__":
    main()
