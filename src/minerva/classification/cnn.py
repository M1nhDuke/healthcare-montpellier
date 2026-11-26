"""3D ResNet-18 on a tumour-centred crop: the main tumour-type classifier (docs/adr/0002).

Input channels: the four z-scored sequences plus the whole-tumour mask. Cropping around the
tumour rather than feeding the whole brain limits how much scanner/site context the model sees.

Usage:
  python -m minerva.classification.cnn train --profile laptop
  python -m minerva.classification.cnn predict --profile laptop --part val
      [--mask-dir outputs/predictions/nnunet/val]   # default: ground-truth masks
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from monai.networks.nets import resnet18
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from minerva.classification.common import (
    CLASSES,
    largest_lesion_centre,
    mask_for,
    to_classification,
    write_predictions,
)
from minerva.data.catalog import Catalog, load_catalog, load_profile, load_yaml
from minerva.data.volumes import CaseCache, PreparedCase, crop_at, load_inputs, prepare
from minerva.evaluation.metrics import classification_scores
from minerva.pipeline.run import load_mask
from minerva.pipeline.schema import Classification, Inputs, Provenance
from minerva.torch_utils import autocast, resolve_device, seed_everything, seed_worker
from minerva.tracking import Tracker

JITTER_VOXELS = 8  # random shift of the crop centre during training


def build_model() -> torch.nn.Module:
    return resnet18(spatial_dims=3, n_input_channels=5, num_classes=len(CLASSES))


def model_input(case: PreparedCase, mask: np.ndarray, size, jitter: int = 0) -> np.ndarray:
    centre = np.asarray(largest_lesion_centre(mask))
    if jitter:
        centre = centre + np.random.randint(-jitter, jitter + 1, size=3)
    channels = np.concatenate(
        [np.asarray(case.image, dtype=np.float32), (mask > 0)[None].astype(np.float32)]
    )
    return crop_at(channels, tuple(centre), tuple(size))


class CropDataset(Dataset):
    def __init__(self, cache: CaseCache, catalog: Catalog, ids: list[str], size, train: bool,
                 mask_dir: Path | None = None):  # fmt: skip
        self.cache, self.catalog, self.ids = cache, catalog, ids
        self.size, self.train, self.mask_dir = tuple(size), train, mask_dir

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i):
        case_id = self.ids[i]
        case = self.cache.get(case_id, self.catalog.inputs(case_id), self.catalog.seg_path(case_id))
        x = model_input(case, mask_for(case, self.mask_dir), self.size,
                        JITTER_VOXELS if self.train else 0)  # fmt: skip
        if self.train:
            for axis in range(1, 4):
                if np.random.rand() < 0.5:
                    x = np.flip(x, axis)
            x[:4] = x[:4] * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.1, 0.1)
        return torch.from_numpy(x.copy()), CLASSES.index(self.catalog.label(case_id))


@torch.no_grad()
def predict_proba(model, loader, device, amp) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        with autocast(device, amp):
            logits = model(x.to(device))
        out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def train(profile: dict, data_cfg: dict, run_dir: Path, seed: int = 0) -> Path:
    cfg = profile["cnn"]
    seed_everything(seed)
    device = resolve_device(profile["device"])
    catalog, cache = load_catalog(data_cfg), CaseCache(profile["cache_dir"])
    train_ids = catalog.ids("train", profile["max_train_cases"], seed)
    val_ids = catalog.ids("val")
    for case_id in train_ids + val_ids:  # build the cache before workers start
        cache.get(case_id, catalog.inputs(case_id), catalog.seg_path(case_id))

    targets = np.array([CLASSES.index(catalog.label(i)) for i in train_ids])
    weights = 1.0 / np.bincount(targets, minlength=len(CLASSES))[targets]
    loader_args = dict(batch_size=cfg["batch_size"], num_workers=profile["num_workers"],
                       worker_init_fn=seed_worker, pin_memory=device.type == "cuda",
                       persistent_workers=profile["num_workers"] > 0)  # fmt: skip
    train_loader = DataLoader(
        CropDataset(cache, catalog, train_ids, cfg["crop_size"], train=True),
        sampler=WeightedRandomSampler(weights, num_samples=len(train_ids), replacement=True),
        # A final batch of one breaks BatchNorm in training mode.
        drop_last=True,
        **loader_args,
    )
    val_loader = DataLoader(
        CropDataset(cache, catalog, val_ids, cfg["crop_size"], train=False), **loader_args
    )

    model = build_model().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=profile["amp"] and device.type == "cuda")
    loss_fn = torch.nn.CrossEntropyLoss()
    run_dir.mkdir(parents=True, exist_ok=True)
    tracker = Tracker(run_dir, "cnn", {**cfg, "train_cases": len(train_ids)},
                      profile["tracking"]["enabled"], profile["tracking"]["project"])  # fmt: skip

    best = -1.0
    y_val = [catalog.label(i) for i in val_ids]
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            with autocast(device, profile["amp"]):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()

        val_probabilities = predict_proba(model, val_loader, device, profile["amp"])
        scores = classification_scores(y_val, val_probabilities, CLASSES)
        metrics = {
            "loss": float(np.mean(losses)),
            "val_balanced_accuracy": scores["balanced_accuracy"],
            "val_macro_f1": scores["macro_f1"],
            "val_log_loss": scores["log_loss"],
        }
        if metrics["val_balanced_accuracy"] > best:
            best = metrics["val_balanced_accuracy"]
            torch.save({"state_dict": model.state_dict(), "config": cfg}, run_dir / "best.pt")
        tracker.log(metrics, step=epoch)
        print(
            f"epoch {epoch}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True
        )

    torch.save({"state_dict": model.state_dict(), "config": cfg}, run_dir / "last.pt")
    tracker.finish()
    return run_dir / "best.pt"


def load_model(checkpoint: Path, device) -> tuple[torch.nn.Module, dict]:
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = build_model()
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval(), state["config"]


class CnnClassifier:
    """Pipeline Classifier backed by a trained checkpoint."""

    def __init__(self, checkpoint: Path, device: str = "cuda", amp: bool = True):
        self.device, self.amp = resolve_device(device), amp
        self.model, self.cfg = load_model(checkpoint, self.device)
        self.provenance = Provenance(model="resnet18-3d", version=Path(checkpoint).name)

    @torch.no_grad()
    def __call__(self, case_id: str, inputs: Inputs, mask_path: Path) -> Classification:
        image, reference = load_inputs(inputs)
        mask, _ = load_mask(mask_path)
        case = prepare(case_id, image, mask, reference)
        x = torch.from_numpy(model_input(case, case.mask, self.cfg["crop_size"]))[None]
        with autocast(self.device, self.amp):
            logits = self.model(x.to(self.device))
        return to_classification(torch.softmax(logits.float(), 1)[0].cpu().numpy(), self.provenance)


def main() -> None:
    parser = argparse.ArgumentParser(description="3D CNN tumour-type classifier")
    parser.add_argument("action", choices=["train", "predict"])
    parser.add_argument("--profile", default="laptop")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/models/cnn"))
    parser.add_argument("--part", default="val", choices=["val", "test"])
    parser.add_argument("--mask-dir", type=Path, default=None)
    args = parser.parse_args()
    profile, data_cfg = load_profile(args.profile), load_yaml(args.data_config)

    if args.action == "train":
        print("best checkpoint:", train(profile, data_cfg, args.run_dir))
        return

    device = resolve_device(profile["device"])
    model, cfg = load_model(args.run_dir / "best.pt", device)
    catalog, cache = load_catalog(data_cfg), CaseCache(profile["cache_dir"])
    ids = catalog.ids(args.part)
    loader = DataLoader(CropDataset(cache, catalog, ids, cfg["crop_size"], False, args.mask_dir),
                        batch_size=cfg["batch_size"])  # fmt: skip
    source = "gt" if args.mask_dir is None else args.mask_dir.parent.name
    out = Path("outputs/predictions/cls_cnn") / f"{args.part}_{source}.csv"
    write_predictions(out, ids, predict_proba(model, loader, device, profile["amp"]))
    print(f"predicted {len(ids)} cases -> {out}")


if __name__ == "__main__":
    main()
