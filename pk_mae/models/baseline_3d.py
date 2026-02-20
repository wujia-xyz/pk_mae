"""
3D CNN baseline for pCR prediction from 4D DCE-MRI.

Architecture:
    - 3D ResNet-18 style (BasicBlock3D with residual connections)
    - Input: (B, 3, 1, 32, 96, 96) → reshaped to (B, 3, 32, 96, 96)
    - 4 stages with [2, 2, 2, 2] blocks, channels [64, 128, 256, 512]
    - AdaptiveAvgPool3d(1) → Linear(512, 1)
    - FocalLoss for class imbalance
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
from torch import Tensor
import pytorch_lightning as pl
from torchmetrics.classification import BinaryAUROC, BinaryF1Score

from pk_mae.models.classifier import FocalLoss


# ---------------------------------------------------------------------------
# 3D Basic Block (ResNet-style)
# ---------------------------------------------------------------------------

class BasicBlock3D(nn.Module):
    """3D residual block with two Conv3d-BN-ReLU layers and skip connection."""

    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm3d(out_channels)

        # Downsample shortcut when dimensions change
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv3d(
                    in_channels, out_channels, kernel_size=1,
                    stride=stride, bias=False,
                ),
                nn.BatchNorm3d(out_channels),
            )

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.relu(out)


# ---------------------------------------------------------------------------
# 3D ResNet-18 Backbone
# ---------------------------------------------------------------------------

class ResNet3D(nn.Module):
    """Minimal 3D ResNet-18 backbone."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        # Stem
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
        )
        # Residual stages
        self.layer1 = self._make_layer(64, 64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, num_blocks=2, stride=2)
        # Pooling
        self.avgpool = nn.AdaptiveAvgPool3d(1)

        self._init_weights()

    @staticmethod
    def _make_layer(
        in_ch: int, out_ch: int, num_blocks: int, stride: int,
    ) -> nn.Sequential:
        layers = [BasicBlock3D(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock3D(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)          # (B, 512, 1, 1, 1)
        return x.flatten(1)          # (B, 512)


# ---------------------------------------------------------------------------
# Baseline3DCNN LightningModule
# ---------------------------------------------------------------------------

class Baseline3DCNN(pl.LightningModule):
    """3D CNN baseline (no SSL) for pCR prediction.

    Parameters
    ----------
    lr : float
        Learning rate for AdamW.
    weight_decay : float
        Weight decay for AdamW.
    max_epochs : int
        T_max for CosineAnnealingLR.
    min_lr : float
        eta_min for CosineAnnealingLR.
    focal_alpha : float
        Alpha for FocalLoss.
    focal_gamma : float
        Gamma for FocalLoss.
    """

    def __init__(
        self,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        max_epochs: int = 100,
        min_lr: float = 1e-6,
        focal_alpha: float = 0.7,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.min_lr = min_lr

        # --- Backbone ---
        self.backbone = ResNet3D(in_channels=3)

        # --- Classification head ---
        self.fc = nn.Linear(512, 1)

        # --- Loss ---
        self.criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

        # --- Metrics ---
        self.train_auroc = BinaryAUROC()
        self.val_auroc = BinaryAUROC()
        self.val_f1 = BinaryF1Score()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        x : (B, T=3, C=1, D=32, H=96, W=96)

        Returns
        -------
        logits : (B, 1)
        """
        # Reshape: squeeze C dim, use T as channels → (B, 3, 32, 96, 96)
        x = x.squeeze(2)
        features = self.backbone(x)   # (B, 512)
        logits = self.fc(features)    # (B, 1)
        return logits

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Tensor:
        x = batch["volume"]   # (B, T, C, D, H, W)
        y = batch["label"]    # (B,)
        logits = self(x)
        loss = self.criterion(logits, y)

        probs = torch.sigmoid(logits.squeeze(-1))
        self.train_auroc.update(probs, y.int())

        self.log("train/loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def on_train_epoch_end(self) -> None:
        self.log("train/auroc", self.train_auroc.compute(), sync_dist=True)
        self.train_auroc.reset()

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> Tensor:
        x = batch["volume"]
        y = batch["label"]
        logits = self(x)
        loss = self.criterion(logits, y)

        probs = torch.sigmoid(logits.squeeze(-1))
        self.val_auroc.update(probs, y.int())
        self.val_f1.update(probs, y.int())

        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def on_validation_epoch_end(self) -> None:
        self.log("val/auroc", self.val_auroc.compute(), prog_bar=True, sync_dist=True)
        self.log("val/f1", self.val_f1.compute(), sync_dist=True)
        self.val_auroc.reset()
        self.val_f1.reset()

    def configure_optimizers(self) -> Dict[str, Any]:
        """AdamW + CosineAnnealingLR."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.max_epochs,
            eta_min=self.min_lr,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }
