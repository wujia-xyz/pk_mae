"""
Pharmacokinetics-inspired asymmetric temporal masking for PK-MAE pretraining.

Physical meaning of the three DCE-MRI time-points:
  T0 (pre-contrast)      -- baseline breast anatomy
  T1 (early enhancement) -- tumour vascular "wash-in" signal
  T2 (late enhancement)  -- "wash-out" dynamics the network must infer

The default PK mask keeps most of T0/T1 visible (15 % masked) while
aggressively masking T2 (85 %), forcing the model to learn the
contrast-agent pharmacokinetic curve from the earlier phases.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Named masking strategies
# ---------------------------------------------------------------------------

STRATEGIES: Dict[str, Tuple[float, float, float]] = {
    "pk_default":    (0.15, 0.15, 0.85),
    "pk_aggressive": (0.10, 0.10, 0.90),
    "pk_mild":       (0.20, 0.20, 0.75),
    "uniform_75":    (0.75, 0.75, 0.75),
    "uniform_90":    (0.90, 0.90, 0.90),
}


def get_mask_strategy(name: str) -> Tuple[float, float, float]:
    """Return ``mask_ratios`` tuple for a named strategy."""
    if name not in STRATEGIES:
        raise KeyError(
            f"Unknown strategy '{name}'. "
            f"Available: {list(STRATEGIES.keys())}"
        )
    return STRATEGIES[name]


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def _mask_one_frame(
    batch_size: int,
    num_patches: int,
    mask_ratio: float,
    device: torch.device,
) -> Tuple[Tensor, Tensor]:
    """Generate a random mask for a single frame.

    Returns
    -------
    mask : (B, N)  binary, 1 = masked, 0 = visible
    ids_shuffle : (B, N)  random permutation used for this frame
    """
    num_keep = max(round(num_patches * (1.0 - mask_ratio)), 0)
    num_keep = min(num_keep, num_patches)

    # random noise -> argsort gives a permutation
    noise = torch.rand(batch_size, num_patches, device=device)
    ids_shuffle = torch.argsort(noise, dim=1)  # (B, N)

    mask = torch.ones(batch_size, num_patches, device=device, dtype=torch.long)
    if num_keep > 0:
        # first `num_keep` positions in the permutation are visible
        keep_indices = ids_shuffle[:, :num_keep]  # (B, num_keep)
        mask.scatter_(1, keep_indices, 0)

    return mask, ids_shuffle


# ---------------------------------------------------------------------------
# PK masking  (per-frame independent masks)
# ---------------------------------------------------------------------------

def generate_pk_mask(
    batch_size: int,
    num_patches_per_frame: int,
    num_frames: int = 3,
    mask_ratios: Tuple[float, ...] = (0.15, 0.15, 0.85),
    device: str = "cuda",
) -> Tuple[Tensor, Tensor, Tensor]:
    """Pharmacokinetics-inspired asymmetric temporal masking.

    Parameters
    ----------
    batch_size : int
    num_patches_per_frame : int
        Number of spatial patches per frame (D/pd * H/ph * W/pw).
    num_frames : int
        Number of temporal frames (default 3 for DCE-MRI).
    mask_ratios : tuple of float
        Per-frame mask ratios.  Length must equal *num_frames*.
    device : str or torch.device

    Returns
    -------
    mask : (B, T*N)
        Binary mask over the flattened sequence. 1 = masked, 0 = visible.
    ids_keep : (B, num_visible)
        Global indices of visible tokens in the T*N sequence.
    ids_restore : (B, T*N)
        Indices that the decoder uses to restore the original token order.
    """
    dev = torch.device(device)
    assert len(mask_ratios) == num_frames, (
        f"mask_ratios length ({len(mask_ratios)}) != num_frames ({num_frames})"
    )

    N = num_patches_per_frame
    T = num_frames
    TN = T * N

    # Build per-frame masks and concatenate
    frame_masks = []
    for t in range(T):
        m, _ = _mask_one_frame(batch_size, N, mask_ratios[t], dev)
        frame_masks.append(m)

    mask = torch.cat(frame_masks, dim=1)  # (B, T*N)

    # Derive ids_keep / ids_restore from the mask
    # We need a consistent shuffle order: visible tokens first, masked second.
    # Use noise-based argsort so each batch element is independent.
    noise = torch.rand(batch_size, TN, device=dev)
    # Push masked positions to the back by adding a large value
    noise_biased = noise + mask.float() * TN  # visible get small values
    ids_shuffle = torch.argsort(noise_biased, dim=1)       # (B, TN)
    ids_restore = torch.argsort(ids_shuffle, dim=1)         # (B, TN)

    num_visible = (mask == 0).sum(dim=1)  # (B,)
    # All batch elements should have the same number of visible tokens
    # because num_keep is deterministic per frame.
    nv = int(num_visible[0].item())
    ids_keep = ids_shuffle[:, :nv]  # (B, nv)

    return mask, ids_keep, ids_restore


# ---------------------------------------------------------------------------
# Tube masking  (same spatial mask across all frames)
# ---------------------------------------------------------------------------

def generate_tube_mask(
    batch_size: int,
    num_patches_per_frame: int,
    num_frames: int = 3,
    mask_ratio: float = 0.75,
    device: str = "cuda",
) -> Tuple[Tensor, Tensor, Tensor]:
    """Tube masking: identical spatial mask replicated across all frames.

    This is the VideoMAE-style masking where the same spatial patches are
    masked (or visible) in every temporal frame.

    Returns the same triple ``(mask, ids_keep, ids_restore)`` as
    :func:`generate_pk_mask`.
    """
    dev = torch.device(device)
    N = num_patches_per_frame
    T = num_frames
    TN = T * N

    # One spatial mask shared across frames
    spatial_mask, _ = _mask_one_frame(batch_size, N, mask_ratio, dev)  # (B, N)
    mask = spatial_mask.repeat(1, T)  # (B, T*N)  -- tile along patch dim

    # ids_keep / ids_restore via the same noise trick
    noise = torch.rand(batch_size, TN, device=dev)
    noise_biased = noise + mask.float() * TN
    ids_shuffle = torch.argsort(noise_biased, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    num_visible = int((mask[0] == 0).sum().item())
    ids_keep = ids_shuffle[:, :num_visible]

    return mask, ids_keep, ids_restore
