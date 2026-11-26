"""Classification benchmark and site-shortcut verdict.

Usage: python -m minerva.evaluation.classification --part val [--source gt]
Reads outputs/predictions/cls_<model>/<part>_<source>.csv; writes evaluation/results/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from minerva.classification.common import CLASSES, read_predictions
from minerva.data.catalog import load_catalog, load_yaml
from minerva.evaluation.metrics import classification_scores

RESULTS = Path("evaluation/results")
MODELS = ("cnn", "radiomics", "site_probe")
CHANCE = 1 / len(CLASSES)
# Balanced accuracy of the site probe above this means models can exploit scanner/site cues.
SHORTCUT_MARGIN = 0.10


def shortcut_verdict(probe_balanced_accuracy: float) -> str:
    if probe_balanced_accuracy > CHANCE + SHORTCUT_MARGIN:
        return (
            f"**Shortcut risk:** non-tumour tissue alone predicts tumour type with balanced "
            f"accuracy {probe_balanced_accuracy:.3f} (chance {CHANCE:.3f}). Part of what the "
            f"classifiers learn may be the hospital or scanner, not the tumour; report this."
        )
    return (
        f"No strong shortcut found: the site probe scores {probe_balanced_accuracy:.3f} "
        f"balanced accuracy (chance {CHANCE:.3f})."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", default="val", choices=["val", "test"])
    parser.add_argument("--source", default="gt", help="mask source: gt, nnunet, segresnet")
    parser.add_argument("--data-config", default="configs/data.yaml")
    args = parser.parse_args()
    catalog = load_catalog(load_yaml(args.data_config))

    results = {}
    for model in MODELS:
        path = Path("outputs/predictions") / f"cls_{model}" / f"{args.part}_{args.source}.csv"
        if path.exists():
            ids, probabilities = read_predictions(path)
            results[model] = classification_scores(
                [catalog.label(i) for i in ids], probabilities, CLASSES
            )

    columns = ["n", "accuracy", "balanced_accuracy", "macro_f1", "log_loss",
               *(f"recall_{c}" for c in CLASSES)]  # fmt: skip
    lines = ["| Model | " + " | ".join(columns) + " |", "|" + "---|" * (len(columns) + 1)]
    for model, s in results.items():
        cells = [str(s[c]) if c == "n" else f"{s[c]:.3f}" for c in columns]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    text = [f"# Classification, {args.part} split, masks: {args.source}", "", *lines, ""]
    for model, s in results.items():
        text += [f"Confusion matrix, {model} (rows = truth, columns = prediction, order "
                 f"{', '.join(CLASSES)}): `{s['confusion']}`", ""]  # fmt: skip
    if "site_probe" in results:
        text.append(shortcut_verdict(results["site_probe"]["balanced_accuracy"]))

    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = f"classification_{args.part}_{args.source}"
    (RESULTS / f"{stem}.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    (RESULTS / f"{stem}.json").write_text(json.dumps(results, indent=2))
    print("\n".join(text))


if __name__ == "__main__":
    main()
