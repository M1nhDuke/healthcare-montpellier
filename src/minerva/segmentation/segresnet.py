"""MONAI SegResNet, the comparison model for nnU-Net (docs/adr/0002).

Usage:
  python -m minerva.segmentation.segresnet train --profile laptop
  python -m minerva.segmentation.segresnet predict --profile laptop --part val
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import SegResNet
from torch.utils.data import DataLoader, Dataset

from minerva.data.catalog import Catalog, load_catalog, load_profile, load_yaml
from minerva.data.volumes import CaseCache, crop_at, load_inputs, prepare, uncrop
from minerva.evaluation.metrics import REGIONS, segmentation_scores
from minerva.pipeline.schema import Inputs, Provenance
from minerva.torch_utils import autocast, resolve_device, seed_everything, seed_worker
from minerva.tracking import Tracker

# Output channel i predicts label value i; BraTS 2023 labels are exactly 0..3.
NUM_CLASSES = 4
FOREGROUND_PROB = 0.67  # share of patches centred on a tumour voxel


NORM_GROUPS = 8  # SegResNet's default GroupNorm


def build_model(init_filters: int) -> SegResNet:
    if init_filters % NORM_GROUPS:
        raise ValueError(f"init_filters must be a multiple of {NORM_GROUPS}, got {init_filters}")
    return SegResNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=NUM_CLASSES,
        init_filters=init_filters,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
        dropout_prob=0.2,
    )


class PatchDataset(Dataset):
    """Random patches from cached cases, biased towards tumour, with random flips."""

    def __init__(self, cache: CaseCache, catalog: Catalog, ids: list[str], patch, length: int):
        self.cache, self.catalog, self.ids = cache, catalog, ids
        self.patch, self.length = tuple(patch), length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, _):
        case_id = self.ids[np.random.randint(len(self.ids))]
        case = self.cache.get(case_id, self.catalog.inputs(case_id), self.catalog.seg_path(case_id))
        if np.random.rand() < FOREGROUND_PROB and case.mask.any():
            candidates = np.argwhere(case.mask > 0)
        else:
            candidates = np.argwhere(case.image[0] != 0)
        centre = candidates[np.random.randint(len(candidates))]
        image = crop_at(np.asarray(case.image, dtype=np.float32), centre, self.patch)
        mask = crop_at(np.asarray(case.mask), centre, self.patch)
        for axis in range(3):
            if np.random.rand() < 0.5:
                image, mask = np.flip(image, axis + 1), np.flip(mask, axis)
        return torch.from_numpy(image.copy()), torch.from_numpy(mask[None].astype(np.int64))


@torch.no_grad()
def predict_volume(
    model, image: np.ndarray, patch, sw_batch_size: int, device, amp: bool
) -> np.ndarray:
    """Sliding-window prediction on a prepared (C, X, Y, Z) image; returns int16 labels."""
    model.eval()
    x = torch.from_numpy(np.asarray(image, dtype=np.float32))[None].to(device)
    with autocast(device, amp):
        logits = sliding_window_inference(
            x, roi_size=tuple(patch), sw_batch_size=sw_batch_size, predictor=model,
            overlap=0.5, mode="gaussian",
        )  # fmt: skip
    return logits.argmax(dim=1)[0].cpu().numpy().astype(np.int16)


def warm_cache(cache: CaseCache, catalog: Catalog, ids: list[str]) -> None:
    for i, case_id in enumerate(ids, 1):
        cache.get(case_id, catalog.inputs(case_id), catalog.seg_path(case_id))
        if i % 25 == 0 or i == len(ids):
            print(f"cache: {i}/{len(ids)}", flush=True)


def train(profile: dict, data_cfg: dict, out_dir: Path, seed: int = 0) -> Path:
    cfg = profile["segresnet"]
    seed_everything(seed)
    device = resolve_device(profile["device"])
    catalog, cache = load_catalog(data_cfg), CaseCache(profile["cache_dir"])
    train_ids = catalog.ids("train", profile["max_train_cases"], seed)
    val_ids = catalog.ids("val", cfg["val_cases"], seed)
    warm_cache(cache, catalog, train_ids + val_ids)

    loader = DataLoader(
        PatchDataset(cache, catalog, train_ids, cfg["patch_size"],
                     cfg["iterations_per_epoch"] * cfg["batch_size"]),
        batch_size=cfg["batch_size"],
        num_workers=profile["num_workers"],
        worker_init_fn=seed_worker,
        persistent_workers=profile["num_workers"] > 0,
        pin_memory=device.type == "cuda",
    )  # fmt: skip
    model = build_model(cfg["init_filters"]).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=cfg["epochs"])
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    scaler = torch.amp.GradScaler(device.type, enabled=profile["amp"] and device.type == "cuda")

    out_dir.mkdir(parents=True, exist_ok=True)
    tracker = Tracker(out_dir, "segresnet", {**cfg, "train_cases": len(train_ids)},
                      profile["tracking"]["enabled"], profile["tracking"]["project"])  # fmt: skip
    best = -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        losses = []
        for image, mask in loader:
            image, mask = image.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            with autocast(device, profile["amp"]):
                loss = loss_fn(model(image), mask)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()
        metrics = {"loss": float(np.mean(losses)), "lr": scheduler.get_last_lr()[0]}

        if epoch % cfg["val_every"] == 0 or epoch == cfg["epochs"]:
            metrics.update(validate(model, cache, catalog, val_ids, cfg, device, profile["amp"],
                                    data_cfg["labels"]))  # fmt: skip
            if metrics["val_mean_dice"] > best:
                best = metrics["val_mean_dice"]
                save_checkpoint(model, cfg, out_dir / "best.pt")
        tracker.log(metrics, step=epoch)
        print(
            f"epoch {epoch}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True
        )

    save_checkpoint(model, cfg, out_dir / "last.pt")
    tracker.finish()
    return out_dir / "best.pt"


def validate(model, cache, catalog, ids, cfg, device, amp, labels) -> dict[str, float]:
    per_region = {region: [] for region in REGIONS}
    for case_id in ids:
        case = cache.get(case_id, catalog.inputs(case_id), catalog.seg_path(case_id))
        pred = predict_volume(
            model, case.image, cfg["patch_size"], cfg["sw_batch_size"], device, amp
        )
        scores = segmentation_scores(pred, np.asarray(case.mask), case.meta.spacing_mm, labels)
        for region in REGIONS:
            per_region[region].append(scores[f"dice_{region}"])
    metrics = {f"val_dice_{r}": float(np.mean(v)) for r, v in per_region.items()}
    metrics["val_mean_dice"] = float(np.mean(list(metrics.values())))
    return metrics


def save_checkpoint(model, cfg: dict, path: Path) -> None:
    torch.save({"state_dict": model.state_dict(), "config": cfg}, path)


def load_model(checkpoint: Path, device) -> tuple[SegResNet, dict]:
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = build_model(state["config"]["init_filters"])
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval(), state["config"]


def save_mask(mask: np.ndarray, affine, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mask.astype(np.int16), np.asarray(affine)), path)
    return path


class SegResNetSegmenter:
    """Pipeline Segmenter backed by a trained SegResNet checkpoint."""

    def __init__(self, checkpoint: Path, device: str = "cuda", amp: bool = True):
        self.device = resolve_device(device)
        self.amp = amp
        self.model, self.cfg = load_model(checkpoint, self.device)
        self.provenance = Provenance(model="monai-segresnet", version=Path(checkpoint).name)

    def __call__(self, case_id: str, inputs: Inputs, work_dir: Path) -> Path:
        image, reference = load_inputs(inputs)
        case = prepare(case_id, image, None, reference)
        pred = predict_volume(
            self.model, case.image, self.cfg["patch_size"], self.cfg["sw_batch_size"],
            self.device, self.amp,
        )  # fmt: skip
        return save_mask(uncrop(pred, case.meta), case.meta.affine, work_dir / f"{case_id}.nii.gz")


def main() -> None:
    parser = argparse.ArgumentParser(description="MONAI SegResNet")
    parser.add_argument("action", choices=["train", "predict"])
    parser.add_argument("--profile", default="laptop")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/models/segresnet"))
    parser.add_argument("--part", default="val", choices=["val", "test"])
    parser.add_argument("--checkpoint", default="best.pt")
    args = parser.parse_args()
    profile, data_cfg = load_profile(args.profile), load_yaml(args.data_config)

    if args.action == "train":
        print("best checkpoint:", train(profile, data_cfg, args.run_dir))
        return

    catalog = load_catalog(data_cfg)
    segmenter = SegResNetSegmenter(
        args.run_dir / args.checkpoint, profile["device"], profile["amp"]
    )
    out_dir = Path("outputs/predictions/segresnet") / args.part
    for case_id in catalog.ids(args.part):
        segmenter(case_id, catalog.inputs(case_id), out_dir)
    (out_dir / "provenance.json").write_text(
        json.dumps(segmenter.provenance.model_dump(mode="json"))
    )
    print(f"predicted {len(catalog.ids(args.part))} cases -> {out_dir}")


if __name__ == "__main__":
    main()
