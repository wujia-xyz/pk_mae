"""PyTorch Lightning DataModule for breast DCE-MRI 4D dataset.

Wraps :class:`BreastDCE4DDataset` and provides train/val/test dataloaders
for both self-supervised pretraining and supervised fine-tuning.
"""

from __future__ import annotations

from typing import Callable, Optional

import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split

from pk_mae.data.dataset_4d import BreastDCE4DDataset, DatasetConfig


class BreastDCEDataModule(pl.LightningDataModule):
    """DataModule for breast DCE-MRI.

    Parameters
    ----------
    csv_path : str
        Path to the metadata CSV.
    data_root : str
        Root directory containing NIfTI data.
    batch_size : int
        Batch size for dataloaders.
    num_workers : int
        Number of dataloader workers.
    target_d, target_h, target_w : int
        Target volume dimensions after resize.
    padding_mm : float
        Padding around tumour ROI in mm.
    split : str or None
        None for pretraining (all data, 90/10 random split).
        "train" for fine-tuning (uses CSV ``test`` column).
    transform : callable or None
        Augmentation transform for training data.
    persistent_workers : bool
        Keep dataloader workers alive between epochs.
    """

    def __init__(
        self,
        csv_path: str,
        data_root: str,
        batch_size: int = 4,
        num_workers: int = 4,
        target_d: int = 32,
        target_h: int = 96,
        target_w: int = 96,
        padding_mm: float = 15.0,
        split: str | None = None,
        transform: Callable | None = None,
        persistent_workers: bool = True,
    ):
        super().__init__()
        self.csv_path = csv_path
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.persistent_workers = persistent_workers and num_workers > 0
        self.split = split
        self.transform = transform

        self.cfg = DatasetConfig(
            target_d=target_d,
            target_h=target_h,
            target_w=target_w,
            padding_mm=padding_mm,
        )

        self.ds_train: Optional[BreastDCE4DDataset] = None
        self.ds_val: Optional[BreastDCE4DDataset] = None
        self.ds_test: Optional[BreastDCE4DDataset] = None

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------

    def setup(self, stage: str | None = None) -> None:
        if self.split is None:
            # Pretraining: use ALL patients, 90/10 random split
            full_ds = BreastDCE4DDataset(
                csv_path=self.csv_path,
                data_root=self.data_root,
                split=None,
                cfg=self.cfg,
                transform=self.transform,
            )
            n = len(full_ds)
            n_train = int(0.9 * n)
            n_val = n - n_train
            self.ds_train, self.ds_val = random_split(full_ds, [n_train, n_val])
        else:
            # Fine-tuning: use CSV's test column (0=train, 1=test, 2=val)
            if stage in (None, "fit"):
                self.ds_train = BreastDCE4DDataset(
                    csv_path=self.csv_path,
                    data_root=self.data_root,
                    split="train",
                    cfg=self.cfg,
                    transform=self.transform,
                )
                self.ds_val = BreastDCE4DDataset(
                    csv_path=self.csv_path,
                    data_root=self.data_root,
                    split="val",
                    cfg=self.cfg,
                    transform=None,
                )
            if stage in (None, "test"):
                self.ds_test = BreastDCE4DDataset(
                    csv_path=self.csv_path,
                    data_root=self.data_root,
                    split="test",
                    cfg=self.cfg,
                    transform=None,
                )

    # ------------------------------------------------------------------
    # dataloaders
    # ------------------------------------------------------------------

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.ds_train,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.ds_val,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.ds_test,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.persistent_workers,
        )
