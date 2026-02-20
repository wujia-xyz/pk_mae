"""3D volumetric augmentation transforms for breast DCE-MRI.

All transforms operate on tensors of shape (T, C, D, H, W) where
T = number of time-points, C = channels, D = depth, H = height, W = width.
Transforms are applied identically across the T dimension so that
temporal contrast relationships are preserved.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_rotation_matrix_2d(angle_rad: float) -> torch.Tensor:
    """Return a 2x2 rotation matrix for the given angle in radians."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.float32)


# ---------------------------------------------------------------------------
# Individual transforms
# ---------------------------------------------------------------------------

class RandomFlip3D:
    """Randomly flip along specified spatial axes.

    Parameters
    ----------
    axes : tuple of int
        Spatial axes to consider (0=D, 1=H, 2=W).  These are relative to
        the (D, H, W) part of the tensor, i.e. dims 2/3/4 of (T,C,D,H,W).
    p : float
        Independent probability of flipping each axis.
    """

    def __init__(self, axes: Sequence[int] = (1, 2), p: float = 0.5):
        self.axes = tuple(axes)
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for ax in self.axes:
            if random.random() < self.p:
                # ax 0->dim2, 1->dim3, 2->dim4
                x = x.flip(dims=(ax + 2,))
        return x


class RandomRotate3D:
    """Random in-plane rotation in the specified 2-axis plane.

    Rotation is performed via ``grid_sample`` so sub-pixel interpolation is
    bilinear.  The same rotation angle is applied to every (T, C) slice.

    Parameters
    ----------
    degrees : float
        Maximum absolute rotation in degrees (sampled uniformly from
        [-degrees, +degrees]).
    axes : tuple of int
        Pair of spatial axes defining the rotation plane (relative to D,H,W).
        Default ``(1, 2)`` = axial in-plane (H-W plane).
    """

    def __init__(self, degrees: float = 10.0, axes: tuple[int, int] = (1, 2)):
        self.degrees = degrees
        self.axes = axes

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        angle = random.uniform(-self.degrees, self.degrees)
        if abs(angle) < 1e-6:
            return x
        angle_rad = math.radians(angle)

        T, C, D, H, W = x.shape
        spatial_dims = [D, H, W]
        ax0, ax1 = self.axes  # indices into (D, H, W)
        dim0, dim1 = spatial_dims[ax0], spatial_dims[ax1]

        # Build affine grid for the 2D rotation in the chosen plane.
        rot = _get_rotation_matrix_2d(angle_rad)

        # We'll iterate over the "other" spatial axis and rotate 2D slices.
        other_ax = ({0, 1, 2} - {ax0, ax1}).pop()

        # Permute so that the rotation plane is the last two dims.
        # Original order: T, C, D(0), H(1), W(2)
        # We want: T, C, other_ax, ax0, ax1  (last two = rotation plane)
        perm = [0, 1] + [other_ax + 2, ax0 + 2, ax1 + 2]
        x_p = x.permute(*perm)  # (T, C, other, dim0, dim1)
        T_, C_, O_, D0, D1 = x_p.shape

        # Flatten T*C*O for batch grid_sample
        flat = x_p.reshape(T_ * C_ * O_, 1, D0, D1)

        # Build 2x3 affine: rotation + zero translation
        theta = torch.zeros(1, 2, 3, dtype=x.dtype, device=x.device)
        theta[0, :2, :2] = rot.to(dtype=x.dtype)
        theta = theta.expand(flat.shape[0], -1, -1)

        grid = F.affine_grid(theta, flat.shape, align_corners=False)
        rotated = F.grid_sample(flat, grid, mode="bilinear",
                                padding_mode="zeros", align_corners=False)

        rotated = rotated.reshape(T_, C_, O_, D0, D1)
        # Inverse permutation
        inv_perm = [0] * 5
        for i, p_idx in enumerate(perm):
            inv_perm[p_idx] = i
        x = rotated.permute(*inv_perm).contiguous()
        return x


class RandomAffine3D:
    """Random scale + translate in the H-W plane.

    Parameters
    ----------
    scale : tuple of float
        (min_scale, max_scale) range.
    translate : float
        Maximum fractional translation in each H/W direction.
    """

    def __init__(self, scale: tuple[float, float] = (0.9, 1.1),
                 translate: float = 0.05):
        self.scale = scale
        self.translate = translate

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        T, C, D, H, W = x.shape
        s = random.uniform(*self.scale)
        tx = random.uniform(-self.translate, self.translate)
        ty = random.uniform(-self.translate, self.translate)

        theta = torch.tensor([
            [s, 0, tx],
            [0, s, ty],
        ], dtype=x.dtype, device=x.device).unsqueeze(0)

        # Apply per-depth-slice across all T*C
        flat = x.reshape(T * C * D, 1, H, W)
        theta_b = theta.expand(flat.shape[0], -1, -1)
        grid = F.affine_grid(theta_b, flat.shape, align_corners=False)
        out = F.grid_sample(flat, grid, mode="bilinear",
                            padding_mode="zeros", align_corners=False)
        return out.reshape(T, C, D, H, W)


class RandomGaussianNoise:
    """Add i.i.d. Gaussian noise.

    Parameters
    ----------
    std : float
        Standard deviation of the noise.
    """

    def __init__(self, std: float = 0.02):
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn_like(x) * self.std


class RandomGaussianBlur3D:
    """Apply Gaussian blur to each 2D H-W slice independently.

    Parameters
    ----------
    sigma : tuple of float
        (min_sigma, max_sigma) range for the Gaussian kernel.
    p : float
        Probability of applying the blur.
    kernel_size : int
        Size of the Gaussian kernel (must be odd).
    """

    def __init__(self, sigma: tuple[float, float] = (0.1, 1.0),
                 p: float = 0.3, kernel_size: int = 5):
        self.sigma = sigma
        self.p = p
        self.kernel_size = kernel_size

    def _gaussian_kernel_2d(self, sigma: float,
                            device: torch.device,
                            dtype: torch.dtype) -> torch.Tensor:
        ks = self.kernel_size
        half = ks // 2
        coords = torch.arange(ks, device=device, dtype=dtype) - half
        g = torch.exp(-0.5 * (coords / sigma) ** 2)
        kernel = g[:, None] * g[None, :]
        kernel = kernel / kernel.sum()
        return kernel.unsqueeze(0).unsqueeze(0)  # (1, 1, ks, ks)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        sigma = random.uniform(*self.sigma)
        T, C, D, H, W = x.shape
        kernel = self._gaussian_kernel_2d(sigma, x.device, x.dtype)
        pad = self.kernel_size // 2

        flat = x.reshape(T * C * D, 1, H, W)
        blurred = F.conv2d(flat, kernel, padding=pad)
        return blurred.reshape(T, C, D, H, W)


# ---------------------------------------------------------------------------
# Composed pipelines
# ---------------------------------------------------------------------------

class Compose3D:
    """Sequentially apply a list of transforms."""

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            x = t(x)
        return x


def pretrain_augmentation() -> Compose3D:
    """Lightweight augmentation for self-supervised pretraining."""
    return Compose3D([
        RandomFlip3D(axes=(1, 2), p=0.5),
        RandomRotate3D(degrees=10, axes=(1, 2)),
        RandomGaussianNoise(std=0.02),
    ])


def finetune_augmentation() -> Compose3D:
    """More aggressive augmentation for supervised fine-tuning."""
    return Compose3D([
        RandomFlip3D(axes=(1, 2), p=0.5),
        RandomRotate3D(degrees=15, axes=(1, 2)),
        RandomAffine3D(scale=(0.9, 1.1), translate=0.05),
        RandomGaussianNoise(std=0.03),
        RandomGaussianBlur3D(sigma=(0.1, 1.0), p=0.3),
    ])
