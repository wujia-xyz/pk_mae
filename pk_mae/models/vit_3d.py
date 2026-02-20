"""
3D Vision Transformer encoder for 4D DCE-MRI data.

Adapted from VideoMAE's tubelet embedding for volumetric medical imaging.
Input shape: (B, T=3, C=1, D=32, H=96, W=96)

Key design choices:
  - ViT-Small (384 dim, 6 heads, 12 depth) to avoid overfitting on ~2k samples
  - Tubelet embedding via 3D convolution per frame: (t=1, d=8, h=8, w=8)
  - 4D separable sinusoidal positional encoding (t + d + h + w)
  - Two forward paths: full (classification) and encoder-only (MAE pretraining)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from timm.models.vision_transformer import Block


# ---------------------------------------------------------------------------
# Positional encoding helpers
# ---------------------------------------------------------------------------

def get_sinusoidal_embed(num_positions: int, dim: int) -> Tensor:
    """Standard sinusoidal positional encoding.

    Returns
    -------
    pe : (num_positions, dim)
    """
    position = torch.arange(num_positions).unsqueeze(1).float()
    div_term = torch.exp(
        torch.arange(0, dim, 2).float() * -(math.log(10000.0) / dim)
    )
    pe = torch.zeros(num_positions, dim)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


def build_4d_sinusoidal_pos_embed(
    num_frames: int,
    grid_d: int,
    grid_h: int,
    grid_w: int,
    embed_dim: int,
) -> Tensor:
    """4D separable sinusoidal positional encoding.

    Splits *embed_dim* into four parts (t, d, h, w), generates per-axis
    sinusoidal embeddings, and concatenates them.

    Returns
    -------
    pos_embed : (1, T * grid_d * grid_h * grid_w, embed_dim)
    """
    # Split embed_dim into 4 parts: t gets remainder, d/h/w share equally
    dim_spatial = embed_dim // 4          # 96 for 384
    dim_t = embed_dim - 3 * dim_spatial   # 96 for 384 (absorbs remainder)

    pe_t = get_sinusoidal_embed(num_frames, dim_t)   # (T, dim_t)
    pe_d = get_sinusoidal_embed(grid_d, dim_spatial)  # (gD, dim_s)
    pe_h = get_sinusoidal_embed(grid_h, dim_spatial)  # (gH, dim_s)
    pe_w = get_sinusoidal_embed(grid_w, dim_spatial)  # (gW, dim_s)

    # Broadcast to full 4D grid then flatten
    N = grid_d * grid_h * grid_w
    TN = num_frames * N

    # Expand each axis to (T, gD, gH, gW, dim_axis) then reshape to (TN, dim_axis)
    pe_t = pe_t[:, None, None, None, :].expand(
        num_frames, grid_d, grid_h, grid_w, dim_t
    ).reshape(TN, dim_t)

    pe_d = pe_d[None, :, None, None, :].expand(
        num_frames, grid_d, grid_h, grid_w, dim_spatial
    ).reshape(TN, dim_spatial)

    pe_h = pe_h[None, None, :, None, :].expand(
        num_frames, grid_d, grid_h, grid_w, dim_spatial
    ).reshape(TN, dim_spatial)

    pe_w = pe_w[None, None, None, :, :].expand(
        num_frames, grid_d, grid_h, grid_w, dim_spatial
    ).reshape(TN, dim_spatial)

    pos_embed = torch.cat([pe_t, pe_d, pe_h, pe_w], dim=-1)  # (TN, embed_dim)
    return pos_embed.unsqueeze(0)  # (1, TN, embed_dim)


# ---------------------------------------------------------------------------
# Tubelet embedding
# ---------------------------------------------------------------------------

class TubeletEmbed(nn.Module):
    """Convert (B, T, C, D, H, W) → (B, T*num_patches_per_frame, embed_dim).

    Uses a 3D convolution applied independently to each frame (tubelet_t=1).
    """

    def __init__(
        self,
        in_chans: int = 1,
        embed_dim: int = 384,
        tubelet_dhw: Tuple[int, int, int] = (8, 8, 8),
    ):
        super().__init__()
        self.tubelet_dhw = tubelet_dhw
        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=tubelet_dhw,
            stride=tubelet_dhw,
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Parameters
        ----------
        x : (B, T, C, D, H, W)

        Returns
        -------
        tokens : (B, T * patches_per_frame, embed_dim)
        """
        B, T, C, D, H, W = x.shape
        # Merge batch and time → (B*T, C, D, H, W)
        x = x.reshape(B * T, C, D, H, W)
        x = self.proj(x)  # (B*T, embed_dim, gD, gH, gW)
        x = x.flatten(2)  # (B*T, embed_dim, patches_per_frame)
        x = x.transpose(1, 2)  # (B*T, patches_per_frame, embed_dim)
        # Restore batch and time → (B, T*patches_per_frame, embed_dim)
        ppf = x.shape[1]
        x = x.reshape(B, T * ppf, -1)
        return x


# ---------------------------------------------------------------------------
# 3D ViT Encoder
# ---------------------------------------------------------------------------

class ViT3DEncoder(nn.Module):
    """3D Vision Transformer encoder for 4D DCE-MRI.

    Parameters
    ----------
    img_size : tuple
        Spatial volume size (D, H, W).  Default ``(32, 96, 96)``.
    in_chans : int
        Number of input channels (1 for single-channel MRI).
    num_frames : int
        Number of temporal frames (T0, T1, T2).
    tubelet_size : tuple
        Tubelet kernel ``(d, h, w)`` — temporal stride is always 1.
    embed_dim : int
        Transformer hidden dimension.
    depth : int
        Number of transformer blocks.
    num_heads : int
        Number of attention heads.
    mlp_ratio : float
        MLP expansion ratio.
    drop_rate : float
        Dropout rate for attention and MLP.
    """

    def __init__(
        self,
        img_size: Tuple[int, int, int] = (32, 96, 96),
        in_chans: int = 1,
        num_frames: int = 3,
        tubelet_size: Tuple[int, int, int] = (8, 8, 8),
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_frames = num_frames

        # Patch grid sizes
        D, H, W = img_size
        d, h, w = tubelet_size
        self.grid_d = D // d
        self.grid_h = H // h
        self.grid_w = W // w
        self.num_patches_per_frame = self.grid_d * self.grid_h * self.grid_w
        self.num_patches = num_frames * self.num_patches_per_frame

        # Tubelet embedding
        self.tubelet_embed = TubeletEmbed(
            in_chans=in_chans,
            embed_dim=embed_dim,
            tubelet_dhw=tubelet_size,
        )

        # 4D separable sinusoidal positional encoding (not learnable)
        pos_embed = build_4d_sinusoidal_pos_embed(
            num_frames, self.grid_d, self.grid_h, self.grid_w, embed_dim,
        )
        self.register_buffer("pos_embed", pos_embed)  # (1, num_patches, embed_dim)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                proj_drop=drop_rate,
                attn_drop=drop_rate,
            )
            for _ in range(depth)
        ])

        # Final layer norm
        self.norm = nn.LayerNorm(embed_dim)

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform for projection, zero bias."""
        w = self.tubelet_embed.proj.weight
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        if self.tubelet_embed.proj.bias is not None:
            nn.init.zeros_(self.tubelet_embed.proj.bias)

    # ----- MAE pretraining path (visible tokens only) -----

    def forward_encoder(self, x: Tensor, ids_keep: Tensor) -> Tensor:
        """Encode only the visible tokens selected by PK-masking.

        Parameters
        ----------
        x : (B, T, C, D, H, W)
        ids_keep : (B, num_visible)  indices into the T*N sequence

        Returns
        -------
        tokens : (B, num_visible, embed_dim)
        """
        tokens = self.tubelet_embed(x)            # (B, T*N, embed_dim)
        tokens = tokens + self.pos_embed           # broadcast over batch

        # Gather visible tokens
        ids = ids_keep.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        tokens = torch.gather(tokens, 1, ids)      # (B, num_visible, embed_dim)

        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        return tokens

    # ----- Classification path (all tokens, no masking) -----

    def forward(self, x: Tensor) -> Tensor:
        """Full forward pass — all tokens, no masking.

        Parameters
        ----------
        x : (B, T, C, D, H, W)

        Returns
        -------
        tokens : (B, T*N, embed_dim)
        """
        tokens = self.tubelet_embed(x)
        tokens = tokens + self.pos_embed

        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        return tokens
