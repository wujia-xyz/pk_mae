"""PK-MAE pretraining entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from pk_mae.data.datamodule import BreastDCEDataModule
from pk_mae.data.transforms_3d import pretrain_augmentation
from pk_mae.models.pk_mae import PKMAE


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # CLI overrides
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.max_epochs is not None:
        cfg["training"]["max_epochs"] = args.max_epochs

    seed = cfg["training"].get("seed", 42)
    pl.seed_everything(seed, workers=True)

    d = cfg["data"]
    ts = d["target_size"]

    # DataModule — split=None uses all patients for pretraining
    dm = BreastDCEDataModule(
        csv_path=d["csv_path"],
        data_root=d["data_root"],
        batch_size=d["batch_size"],
        num_workers=d["num_workers"],
        target_d=ts[0], target_h=ts[1], target_w=ts[2],
        padding_mm=d["padding_mm"],
        split=None,
        transform=pretrain_augmentation(),
    )

    # Model
    m = cfg["model"]
    enc = m["encoder"]
    dec = m["decoder"]
    tub = tuple(m["tubelet_size"])
    opt = cfg["optimizer"]
    sch = cfg["scheduler"]
    t = cfg["training"]

    model = PKMAE(
        img_size=tuple(ts),
        tubelet_size=tub,
        encoder_embed_dim=enc["embed_dim"],
        encoder_depth=enc["depth"],
        encoder_num_heads=enc["num_heads"],
        encoder_mlp_ratio=enc["mlp_ratio"],
        decoder_embed_dim=dec["embed_dim"],
        decoder_depth=dec["depth"],
        decoder_num_heads=dec["num_heads"],
        mask_strategy=m["mask_strategy"],
        lambda_t2=m["lambda_t2"],
        lr=opt["lr"],
        weight_decay=opt["weight_decay"],
        betas=tuple(opt["betas"]),
        warmup_epochs=sch["warmup_epochs"],
        max_epochs=t["max_epochs"],
        min_lr=sch["min_lr"],
    )

    # Callbacks
    out_dir = Path("outputs/pk_mae_pretrain")
    out_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            dirpath=str(out_dir),
            filename="best",
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    trainer = pl.Trainer(
        max_epochs=t["max_epochs"],
        precision=t["precision"],
        gradient_clip_val=t["gradient_clip_val"],
        accumulate_grad_batches=t.get("accumulate_grad_batches", 1),
        callbacks=callbacks,
        deterministic=False,
        default_root_dir=str(out_dir),
    )

    trainer.fit(model, datamodule=dm)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PK-MAE pretraining")
    parser.add_argument(
        "--config", type=str, default="pk_mae/configs/pretrain.yaml",
    )
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main()
