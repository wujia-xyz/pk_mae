"""
PK-MAE: Pharmacokinetics-inspired Masked Autoencoder for 4D DCE-MRI.

Complete MAE pretraining framework with:
  - ViT3DEncoder (processes only visible tokens)
  - Lightweight Transformer decoder (4 layers, 192 dim, 3 heads)
  - PK-aware asymmetric masking
  - MSE reconstruction loss with T2-frame weighting
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from timm.models.vision_transformer import Block
import pytorch_lightning as pl

from pk_mae.models.vit_3d import ViT3DEncoder, build_4d_sinusoidal_pos_embed
from pk_mae.models.pk_masking import generate_pk_mask, get_mask_strategy


class PKMAE(pl.LightningModule):
    """Masked Autoencoder with PK-aware temporal masking for DCE-MRI.

    Components
    ----------
    encoder : ViT3DEncoder — processes only visible tokens (384 dim, 12 layers)
    decoder : Lightweight Transformer (192 dim, 4 layers, 3 heads)
    pk_masking : generate_pk_mask() from pk_masking module

    Forward flow
    -------------
    1. patch_embed(x) -> all_tokens (B, 1728, 384)
    2. pk_mask -> visible_tokens (B, ~1065, 384)
    3. encoder(visible_tokens) -> latent (B, ~1065, 384)
    4. Insert mask_tokens -> full_tokens (B, 1728, 192)
    5. decoder(full_tokens) -> pred (B, 1728, patch_pixels)
    6. loss = MSE(pred[masked], target[masked])
    """

    def __init__(
        self,
        # Encoder params
        img_size: Tuple[int, int, int] = (32, 96, 96),
        in_chans: int = 1,
        num_frames: int = 3,
        tubelet_size: Tuple[int, int, int] = (8, 8, 8),
        encoder_embed_dim: int = 384,
        encoder_depth: int = 12,
        encoder_num_heads: int = 6,
        encoder_mlp_ratio: float = 4.0,
        encoder_drop_rate: float = 0.0,
        # Decoder params
        decoder_embed_dim: int = 192,
        decoder_depth: int = 4,
        decoder_num_heads: int = 3,
        decoder_mlp_ratio: float = 4.0,
        # Masking
        mask_strategy: str = "pk_default",
        # Loss
        lambda_t2: float = 2.0,
        # Optimizer
        lr: float = 1.5e-4,
        weight_decay: float = 0.05,
        betas: Tuple[float, float] = (0.9, 0.95),
        warmup_epochs: int = 10,
        max_epochs: int = 200,
        min_lr: float = 1e-6,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.in_chans = in_chans
        self.lambda_t2 = lambda_t2
        self.mask_strategy = mask_strategy

        # Derived grid sizes
        D, H, W = img_size
        td, th, tw = tubelet_size
        self.grid_d = D // td
        self.grid_h = H // th
        self.grid_w = W // tw
        self.patches_per_frame = self.grid_d * self.grid_h * self.grid_w
        self.num_patches = num_frames * self.patches_per_frame
        self.patch_pixels = td * th * tw * in_chans  # 8*8*8*1 = 512

        # --- Encoder ---
        self.encoder = ViT3DEncoder(
            img_size=img_size,
            in_chans=in_chans,
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            embed_dim=encoder_embed_dim,
            depth=encoder_depth,
            num_heads=encoder_num_heads,
            mlp_ratio=encoder_mlp_ratio,
            drop_rate=encoder_drop_rate,
        )

        # --- Decoder ---
        self.decoder_embed = nn.Linear(encoder_embed_dim, decoder_embed_dim, bias=True)

        # Learnable mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        # Decoder positional encoding (separate sinusoidal)
        decoder_pos_embed = build_4d_sinusoidal_pos_embed(
            num_frames, self.grid_d, self.grid_h, self.grid_w, decoder_embed_dim,
        )
        self.register_buffer("decoder_pos_embed", decoder_pos_embed)

        # Decoder transformer blocks
        self.decoder_blocks = nn.ModuleList([
            Block(
                dim=decoder_embed_dim,
                num_heads=decoder_num_heads,
                mlp_ratio=decoder_mlp_ratio,
                qkv_bias=True,
            )
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)

        # Prediction head: project to per-patch pixel values
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.patch_pixels, bias=True)

        # Optimizer hparams
        self.lr = lr
        self.weight_decay = weight_decay
        self.betas = betas
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.min_lr = min_lr

    # ------------------------------------------------------------------
    # Patchify / Unpatchify
    # ------------------------------------------------------------------

    def patchify(self, x: Tensor) -> Tensor:
        """Convert input volume to per-patch pixel targets.

        Parameters
        ----------
        x : (B, T, C, D, H, W)

        Returns
        -------
        patches : (B, num_patches, patch_pixels)
        """
        B, T, C, D, H, W = x.shape
        td, th, tw = self.tubelet_size
        gd, gh, gw = self.grid_d, self.grid_h, self.grid_w

        # (B, T, C, gd, td, gh, th, gw, tw)
        x = x.reshape(B, T, C, gd, td, gh, th, gw, tw)
        # (B, T, gd, gh, gw, C, td, th, tw)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6, 8).contiguous()
        # (B, T * gd * gh * gw, C * td * th * tw)
        x = x.reshape(B, T * gd * gh * gw, C * td * th * tw)
        return x

    def unpatchify(self, patches: Tensor) -> Tensor:
        """Inverse of patchify: reconstruct volume from patches.

        Parameters
        ----------
        patches : (B, num_patches, patch_pixels)

        Returns
        -------
        x : (B, T, C, D, H, W)
        """
        B = patches.shape[0]
        T = self.num_frames
        C = self.in_chans
        td, th, tw = self.tubelet_size
        gd, gh, gw = self.grid_d, self.grid_h, self.grid_w

        # (B, T, gd, gh, gw, C, td, th, tw)
        patches = patches.reshape(B, T, gd, gh, gw, C, td, th, tw)
        # (B, T, C, gd, td, gh, th, gw, tw)
        patches = patches.permute(0, 1, 5, 2, 6, 3, 7, 4, 8).contiguous()
        # (B, T, C, D, H, W)
        x = patches.reshape(B, T, C, gd * td, gh * th, gw * tw)
        return x

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward_decoder(
        self,
        latent: Tensor,
        ids_restore: Tensor,
    ) -> Tensor:
        """Decode latent visible tokens back to per-patch pixel predictions.

        Parameters
        ----------
        latent : (B, num_visible, encoder_embed_dim)
        ids_restore : (B, num_patches) — indices to unshuffle tokens

        Returns
        -------
        pred : (B, num_patches, patch_pixels)
        """
        # Project encoder output to decoder dimension
        x = self.decoder_embed(latent)  # (B, num_visible, decoder_embed_dim)

        B, nv, D = x.shape
        num_patches = ids_restore.shape[1]
        num_masked = num_patches - nv

        # Create mask tokens for masked positions
        mask_tokens = self.mask_token.expand(B, num_masked, -1)

        # Concatenate visible + mask tokens
        x = torch.cat([x, mask_tokens], dim=1)  # (B, num_patches, D)

        # Unshuffle to original order using ids_restore
        ids = ids_restore.unsqueeze(-1).expand(-1, -1, D)
        x = torch.gather(x, 1, ids)  # (B, num_patches, D)

        # Add decoder positional encoding
        x = x + self.decoder_pos_embed

        # Decoder transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        # Predict pixel values
        pred = self.decoder_pred(x)  # (B, num_patches, patch_pixels)
        return pred

    def forward(
        self, x: Tensor, mask_ratios: Optional[Tuple[float, ...]] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Full MAE forward pass.

        Parameters
        ----------
        x : (B, T, C, D, H, W)
        mask_ratios : optional override for per-frame mask ratios

        Returns
        -------
        loss : scalar
        pred : (B, num_patches, patch_pixels)
        mask : (B, num_patches)
        loss_dict : dict with per-component losses
        """
        B = x.shape[0]

        # Get mask ratios from strategy
        if mask_ratios is None:
            mask_ratios = get_mask_strategy(self.mask_strategy)

        # Generate PK mask
        mask, ids_keep, ids_restore = generate_pk_mask(
            batch_size=B,
            num_patches_per_frame=self.patches_per_frame,
            num_frames=self.num_frames,
            mask_ratios=mask_ratios,
            device=x.device,
        )

        # Encode visible tokens
        latent = self.encoder.forward_encoder(x, ids_keep)

        # Decode
        pred = self.forward_decoder(latent, ids_restore)

        # Reconstruction target
        target = self.patchify(x)

        # Compute loss
        loss, loss_dict = self.compute_loss(pred, target, mask)

        return loss, pred, mask, loss_dict

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def compute_loss(
        self, pred: Tensor, target: Tensor, mask: Tensor,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """MSE reconstruction loss with T2-frame weighting.

        Parameters
        ----------
        pred : (B, num_patches, patch_pixels)
        target : (B, num_patches, patch_pixels)
        mask : (B, num_patches), 1 = masked, 0 = visible

        Returns
        -------
        total_loss : scalar
        loss_dict : {'loss_t01': ..., 'loss_t2': ...}
        """
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # per-patch MSE, (B, num_patches)

        # Separate T2 frame loss for weighting
        # Patches are ordered: [T0 patches | T1 patches | T2 patches]
        # T0+T1 occupy first 2*patches_per_frame positions
        ppf = self.patches_per_frame
        t2_mask = mask.clone().float()
        t2_mask[:, :2 * ppf] = 0  # zero out T0 and T1 — keep only T2
        t01_mask = mask.float() - t2_mask

        loss_t01 = (loss * t01_mask).sum() / t01_mask.sum().clamp(min=1)
        loss_t2 = (loss * t2_mask).sum() / t2_mask.sum().clamp(min=1)

        total_loss = loss_t01 + self.lambda_t2 * loss_t2

        return total_loss, {"loss_t01": loss_t01, "loss_t2": loss_t2}

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Tensor:
        x = batch["volume"]  # (B, T, C, D, H, W)
        loss, pred, mask, loss_dict = self.forward(x)

        self.log("train/loss", loss, prog_bar=True, sync_dist=True)
        self.log("train/loss_t01", loss_dict["loss_t01"], sync_dist=True)
        self.log("train/loss_t2", loss_dict["loss_t2"], sync_dist=True)
        return loss

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> Tensor:
        x = batch["volume"]
        loss, pred, mask, loss_dict = self.forward(x)

        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        self.log("val/loss_t01", loss_dict["loss_t01"], sync_dist=True)
        self.log("val/loss_t2", loss_dict["loss_t2"], sync_dist=True)
        return loss

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=self.warmup_epochs,
            T_mult=1,
            eta_min=self.min_lr,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }
