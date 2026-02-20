"""
Supervised fine-tuning classifier for pCR prediction from 4D DCE-MRI.

Architecture:
    - Pretrained ViT3DEncoder (from PK-MAE checkpoint)
    - Classification head: LayerNorm → Linear → GELU → Dropout → Linear
    - Focal Loss for class imbalance (29.8% positive rate)

Fine-tuning strategy:
    - First `freeze_epochs` epochs: encoder frozen, only head trains
    - After: encoder unfrozen with `encoder_lr_scale` × base LR
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import pytorch_lightning as pl
from torchmetrics.classification import BinaryAUROC, BinaryF1Score

from pk_mae.models.vit_3d import ViT3DEncoder


# ---------------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Focal Loss for binary classification with class imbalance.

    Parameters
    ----------
    alpha : float
        Weight for positive class. 0.7 gives higher weight to positives.
    gamma : float
        Focusing parameter. Reduces loss for easy-to-classify samples.
    """

    def __init__(self, alpha: float = 0.7, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute focal loss.

        Parameters
        ----------
        logits : (B, 1) raw logits
        targets : (B,) binary labels {0, 1}

        Returns
        -------
        loss : scalar
        """
        bce = F.binary_cross_entropy_with_logits(
            logits.squeeze(-1), targets.float(), reduction="none",
        )
        pt = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal = alpha_t * (1 - pt) ** self.gamma * bce
        return focal.mean()


# ---------------------------------------------------------------------------
# PCR Classifier
# ---------------------------------------------------------------------------

class PCRClassifier(pl.LightningModule):
    """Supervised pCR classifier built on pretrained ViT3DEncoder.

    Parameters
    ----------
    pretrained_ckpt : str or None
        Path to PK-MAE checkpoint. If None, encoder starts from scratch.
    freeze_epochs : int
        Number of initial epochs to freeze the encoder.
    encoder_lr_scale : float
        Multiplier for encoder LR relative to head LR.
    dropout : float
        Dropout rate in classification head.
    focal_alpha : float
        Alpha for FocalLoss.
    focal_gamma : float
        Gamma for FocalLoss.
    lr : float
        Base learning rate (for head).
    weight_decay : float
        AdamW weight decay.
    max_epochs : int
        Total training epochs (for cosine scheduler).
    min_lr : float
        Minimum LR for cosine annealing.
    """

    def __init__(
        self,
        # Encoder architecture
        img_size: Tuple[int, int, int] = (32, 96, 96),
        in_chans: int = 1,
        num_frames: int = 3,
        tubelet_size: Tuple[int, int, int] = (8, 8, 8),
        embed_dim: int = 384,
        encoder_depth: int = 12,
        encoder_num_heads: int = 6,
        encoder_mlp_ratio: float = 4.0,
        encoder_drop_rate: float = 0.0,
        # Fine-tuning
        pretrained_ckpt: Optional[str] = None,
        freeze_epochs: int = 5,
        encoder_lr_scale: float = 0.1,
        dropout: float = 0.3,
        # Loss
        focal_alpha: float = 0.7,
        focal_gamma: float = 2.0,
        # Optimizer
        lr: float = 5e-5,
        weight_decay: float = 0.01,
        max_epochs: int = 50,
        min_lr: float = 1e-7,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.freeze_epochs = freeze_epochs
        self.encoder_lr_scale = encoder_lr_scale
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.min_lr = min_lr

        # --- Encoder ---
        self.encoder = ViT3DEncoder(
            img_size=img_size,
            in_chans=in_chans,
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            embed_dim=embed_dim,
            depth=encoder_depth,
            num_heads=encoder_num_heads,
            mlp_ratio=encoder_mlp_ratio,
            drop_rate=encoder_drop_rate,
        )

        # Load pretrained weights if provided
        if pretrained_ckpt is not None:
            self._load_pretrained(pretrained_ckpt)

        # --- Classification head ---
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

        # --- Loss ---
        self.criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

        # --- Metrics ---
        self.train_auroc = BinaryAUROC()
        self.val_auroc = BinaryAUROC()
        self.val_f1 = BinaryF1Score()

    def _load_pretrained(self, ckpt_path: str) -> None:
        """Load encoder weights from a PK-MAE checkpoint."""
        ckpt = torch.load(ckpt_path, map_location="cpu")
        encoder_state = {
            k.replace("encoder.", ""): v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("encoder.")
        }
        self.encoder.load_state_dict(encoder_state)

    # ------------------------------------------------------------------
    # Freeze / Unfreeze
    # ------------------------------------------------------------------

    def freeze_encoder(self) -> None:
        """Freeze all encoder parameters."""
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self) -> None:
        """Unfreeze all encoder parameters."""
        for p in self.encoder.parameters():
            p.requires_grad = True

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass: encoder → GAP → head.

        Parameters
        ----------
        x : (B, T, C, D, H, W)

        Returns
        -------
        logits : (B, 1)
        """
        tokens = self.encoder(x)       # (B, 1728, 384)
        gap = tokens.mean(dim=1)       # (B, 384) — Global Average Pooling
        logits = self.head(gap)        # (B, 1)
        return logits

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def on_train_epoch_start(self) -> None:
        """Freeze encoder for warmup epochs, unfreeze after."""
        if self.current_epoch < self.freeze_epochs:
            self.freeze_encoder()
        else:
            self.unfreeze_encoder()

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
        """AdamW with layer-wise LR: encoder gets `encoder_lr_scale` × base LR."""
        encoder_params = list(self.encoder.parameters())
        head_params = list(self.head.parameters())

        param_groups = [
            {"params": encoder_params, "lr": self.lr * self.encoder_lr_scale},
            {"params": head_params, "lr": self.lr},
        ]

        optimizer = torch.optim.AdamW(
            param_groups,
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
