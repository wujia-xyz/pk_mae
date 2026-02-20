"""pCR classification fine-tuning entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint, EarlyStopping, LearningRateMonitor,
)

from pk_mae.data.datamodule import BreastDCEDataModule
from pk_mae.data.transforms_3d import finetune_augmentation
from pk_mae.models.classifier import PCRClassifier


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.max_epochs is not None:
        cfg["training"]["max_epochs"] = args.max_epochs

    seed = cfg["training"].get("seed", 42)
    pl.seed_everything(seed, workers=True)

    d = cfg["data"]
    ts = d["target_size"]

    dm = BreastDCEDataModule(
        csv_path=d["csv_path"],
        data_root=d["data_root"],
        batch_size=d["batch_size"],
        num_workers=d["num_workers"],
        target_d=ts[0], target_h=ts[1], target_w=ts[2],
        padding_mm=d["padding_mm"],
        split="train",
        transform=finetune_augmentation(),
    )

    # Model
    m = cfg.get("model", {})
    opt = cfg["optimizer"]
    sch = cfg["scheduler"]
    loss = cfg["loss"]
    t = cfg["training"]
    ts = d["target_size"]

    model = PCRClassifier(
        img_size=tuple(ts),
        pretrained_ckpt=m.get("pretrained_ckpt"),
        freeze_epochs=m.get("freeze_epochs", 5),
        encoder_lr_scale=m.get("encoder_lr_scale", 0.1),
        dropout=m.get("dropout", 0.3),
        focal_alpha=loss["alpha"],
        focal_gamma=loss["gamma"],
        lr=opt["lr"],
        weight_decay=opt["weight_decay"],
        max_epochs=t["max_epochs"],
        min_lr=sch["eta_min"],
    )

    # Callbacks
    out_dir = Path("outputs/pk_mae_finetune")
    out_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            dirpath=str(out_dir),
            filename="best",
            monitor="val/auroc",
            mode="max",
            save_top_k=1,
            save_last=True,
        ),
        EarlyStopping(
            monitor="val/auroc",
            mode="max",
            patience=t.get("patience", 15),
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    trainer = pl.Trainer(
        max_epochs=t["max_epochs"],
        precision=t["precision"],
        gradient_clip_val=t["gradient_clip_val"],
        callbacks=callbacks,
        deterministic=False,
        default_root_dir=str(out_dir),
    )

    trainer.fit(model, datamodule=dm)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="pCR fine-tuning")
    parser.add_argument(
        "--config", type=str, default="pk_mae/configs/finetune.yaml",
    )
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()
