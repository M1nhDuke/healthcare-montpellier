"""Segmentation benchmark: Dice and HD95 per BraTS region for each model's predictions.

Usage: python -m minerva.evaluation.segmentation --models nnunet segresnet --part val
Reads outputs/predictions/<model>/<part>/<case_id>.nii.gz; writes evaluation/results/.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from minerva.data.catalog import load_catalog, load_yaml
from minerva.evaluation.metrics import REGIONS
from minerva.evaluation.metrics import segmentation_scores as score_case
from minerva.pipeline.run import load_mask

RESULTS = Path("evaluation/results")


def evaluate_model(pred_dir: Path, ids: list[str], catalog, labels) -> list[dict]:
    rows = []
    for case_id in ids:
        pred, spacing = load_mask(pred_dir / f"{case_id}.nii.gz")
        gt, _ = load_mask(catalog.seg_path(case_id))
        rows.append({"case_id": case_id, "tumour_type": catalog.label(case_id),
                     **score_case(pred, gt, spacing, labels)})  # fmt: skip
    return rows


def summary_table(results: dict[str, list[dict]]) -> str:
    """Markdown: mean ± sd per region; one row per model, plus one per model and tumour type."""
    metrics = [f"dice_{r}" for r in REGIONS] + [f"hd95_{r}" for r in REGIONS]
    header = "| Model | Subset | n | " + " | ".join(metrics) + " |"
    lines = [header, "|" + "---|" * (len(metrics) + 3)]
    for model, rows in results.items():
        groups = {"all": rows}
        for t in sorted({r["tumour_type"] for r in rows}):
            groups[t] = [r for r in rows if r["tumour_type"] == t]
        for subset, group in groups.items():
            cells = []
            for m in metrics:
                values = np.array([r[m] for r in group])
                cells.append(f"{values.mean():.3f} ± {values.std():.3f}" if m.startswith("dice")
                             else f"{values.mean():.1f} ± {values.std():.1f}")  # fmt: skip
            lines.append(f"| {model} | {subset} | {len(group)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=["nnunet", "segresnet"])
    parser.add_argument("--part", default="val", choices=["val", "test"])
    parser.add_argument("--data-config", default="configs/data.yaml")
    args = parser.parse_args()
    data_cfg = load_yaml(args.data_config)
    catalog = load_catalog(data_cfg)
    ids = catalog.ids(args.part)

    results = {}
    RESULTS.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        rows = evaluate_model(Path("outputs/predictions") / model / args.part, ids, catalog,
                              data_cfg["labels"])  # fmt: skip
        with (RESULTS / f"segmentation_{model}_{args.part}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        results[model] = rows

    table = summary_table(results)
    (RESULTS / f"segmentation_{args.part}.md").write_text(
        f"# Segmentation, {args.part} split\n\nDice (higher is better), HD95 in mm (lower is "
        f"better), mean ± sd over cases.\n\n{table}\n",
        encoding="utf-8",
    )
    print(table)


if __name__ == "__main__":
    main()
