"""Gradio demo: pick a test-split case or upload one, get the overlay viewer and French report.

Usage: python -m minerva.demo.app   (needs the `demo` extra and trained models)
Set MINERVA_PROFILE=hpc to use the HPC hardware profile; the default is laptop.
"""

from __future__ import annotations

import json
import os
import tempfile
from functools import cache
from pathlib import Path

import gradio as gr
import nibabel as nib
import numpy as np
from omegaconf import OmegaConf

from minerva.data.index import CaseRecord
from minerva.pipeline.factory import build_classifier, build_segmenter
from minerva.pipeline.run import inputs_from_case_dir, load_mask, report_settings, run_case
from minerva.pipeline.schema import Inputs, Sequence
from minerva.pipeline.visual import intensity_window, overlay_slice
from minerva.reporting.glossary import DISCLAIMER


def _load(path: str) -> dict:
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


DATA_CFG = _load("configs/data.yaml")
SEG_CFG = _load("configs/segmentation.yaml")
CLS_CFG = _load("configs/classification.yaml")
NLP_CFG = _load("configs/nlp.yaml")
PROFILE = _load(f"configs/{os.environ.get('MINERVA_PROFILE', 'laptop')}.yaml")
LABELS = DATA_CFG["labels"]


# Models load once per process, not per click.
@cache
def make_segmenter():
    return build_segmenter(SEG_CFG, PROFILE)


@cache
def make_classifier():
    return build_classifier(CLS_CFG, PROFILE, LABELS)


def test_cases() -> dict[str, str]:
    """Test-split case id -> folder; the demo never shows train or val cases (docs/adr/0001)."""
    index_path, split_path = Path(DATA_CFG["index_path"]), Path(DATA_CFG["split_path"])
    if not (index_path.exists() and split_path.exists()):
        return {}
    test_ids = set(json.loads(split_path.read_text())["test"])
    records = [CaseRecord(**r) for r in json.loads(index_path.read_text())]
    return {r.case_id: r.directory for r in records if r.case_id in test_ids}


def inputs_from_uploads(paths: list[str]) -> tuple[str, Inputs]:
    by_sequence, case_ids = {}, set()
    for path in paths:
        name = Path(path).name
        for sequence in Sequence:
            suffix = f"-{sequence.value}.nii.gz"
            if name.endswith(suffix):
                by_sequence[sequence] = Path(path)
                case_ids.add(name[: -len(suffix)])
    if len(case_ids) != 1:
        raise gr.Error("Upload the four sequences of one case, named <case_id>-t1n.nii.gz etc.")
    return case_ids.pop(), Inputs(sequences=by_sequence)


def analyse(case_id: str | None, uploads: list[str] | None):
    if uploads:
        case_id, inputs = inputs_from_uploads(uploads)
    elif case_id:
        case_id, inputs = inputs_from_case_dir(Path(test_cases()[case_id]))
    else:
        raise gr.Error("Choose a test case or upload one.")

    work_dir = Path(tempfile.mkdtemp(prefix=f"minerva-{case_id}-"))
    result = run_case(
        case_id,
        inputs,
        make_segmenter(),
        work_dir,
        LABELS,
        SEG_CFG["min_lesion_ml"],
        report_settings(NLP_CFG),
        make_classifier(),
    )

    volume = np.asarray(nib.load(inputs.sequences[Sequence.T1C]).dataobj, dtype=np.float32)
    mask, _ = load_mask(result.findings.segmentation.mask_path)
    lesions = result.findings.segmentation.lesions
    # Start on the slice through the centre of the largest lesion.
    if lesions:
        (_, _, z0), (_, _, z1) = lesions[0].bbox_voxels
        z = (z0 + z1) // 2
    else:
        z = volume.shape[2] // 2
    state = {"volume": volume, "mask": mask, "window": intensity_window(volume)}
    return (
        state,
        gr.Slider(minimum=0, maximum=volume.shape[2] - 1, value=z, step=1, interactive=True),
        render(state, z),
        result.final.text,
        str(result.findings_path),
    )


def render(state: dict | None, z: int):
    if not state:
        return None
    return overlay_slice(state["volume"], state["mask"], int(z), LABELS, state["window"])


def build() -> gr.Blocks:
    with gr.Blocks(title="Minerva") as demo:
        gr.Markdown(f"# Minerva: IRM cérébrale → compte rendu\n\n> ⚠️ {DISCLAIMER}")
        state = gr.State()
        with gr.Row():
            with gr.Column(scale=1):
                case = gr.Dropdown(sorted(test_cases()), label="Cas du jeu de test")
                uploads = gr.File(
                    file_count="multiple", type="filepath", label="…ou 4 séquences NIfTI"
                )
                run = gr.Button("Analyser", variant="primary")
                findings = gr.File(label="findings.json")
            with gr.Column(scale=2):
                image = gr.Image(label="T1 après gadolinium + segmentation", type="numpy")
                z = gr.Slider(minimum=0, maximum=1, value=0, step=1, label="Coupe axiale")
        report = gr.Textbox(label="Compte rendu", lines=18)

        run.click(analyse, [case, uploads], [state, z, image, report, findings])
        z.change(render, [state, z], image)
    return demo


if __name__ == "__main__":
    build().launch()
