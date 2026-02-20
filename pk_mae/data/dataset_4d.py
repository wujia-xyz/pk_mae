"""4D volumetric dataset for breast DCE-MRI.

Loads three NIfTI time-points (pre / early-post / late-post) per patient,
crops the 3-D tumour ROI with padding, normalises, resizes to a fixed grid,
and stacks them into a ``(T=3, C=1, D, H, W)`` float32 tensor.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


# ===================================================================
# Path resolution (adapted from repro/data/path_resolver.py)
# ===================================================================

@dataclass(frozen=True)
class DataRoots:
    spy1_dce_dir: Path
    spy2_dce_dir: Path
    duke_dce_dir: Path


def _infer_dataset_from_pid(pid: str) -> str:
    if pid.startswith("ISPY1_"):
        return "spy1"
    if pid.startswith("ISPY2-") or pid.startswith("ACRIN-6698-"):
        return "spy2"
    if pid.startswith("Breast_MRI_"):
        return "duke"
    raise ValueError(f"Unsupported patient id format: {pid}")


def _candidate_file_names(pid: str, acq_idx: int, dataset: str) -> list[str]:
    if dataset == "spy1":
        return [f"{pid}_spy1_vis1_dce_aqc_{acq_idx}.nii.gz"]
    if dataset == "spy2":
        return [f"{pid}_spy2_vis1_dce_aqc_{acq_idx}.nii.gz"]
    if dataset == "duke":
        return [
            f"{pid}_duke_dce_aqc_{acq_idx}.nii.gz",
            f"{pid}_duke_aqc_{acq_idx}.nii.gz",
        ]
    raise ValueError(f"Unsupported dataset '{dataset}'")


def _resolve_duke_latest_acquisition(base_dir: Path, pid: str) -> Path | None:
    pattern = re.compile(rf"^{re.escape(pid)}_duke(?:_dce)?_aqc_(\d+)\.nii\.gz$")
    candidates: list[tuple[int, Path]] = []
    for p in base_dir.glob(f"{pid}_duke*_aqc_*.nii.gz"):
        match = pattern.match(p.name)
        if not match:
            continue
        candidates.append((int(match.group(1)), p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def _resolve_dce_file(pid: str, acq_idx: int, roots: DataRoots) -> Path:
    dataset = _infer_dataset_from_pid(pid)
    base_dir = {"spy1": roots.spy1_dce_dir,
                "spy2": roots.spy2_dce_dir,
                "duke": roots.duke_dce_dir}[dataset]
    for name in _candidate_file_names(pid, acq_idx, dataset):
        candidate = base_dir / name
        if candidate.is_file():
            return candidate
    if dataset == "duke":
        fallback = _resolve_duke_latest_acquisition(base_dir, pid)
        if fallback is not None:
            return fallback
    expected = ", ".join(_candidate_file_names(pid, acq_idx, dataset))
    raise FileNotFoundError(
        f"Could not find DCE file for pid={pid}, acq={acq_idx}. "
        f"Checked under {base_dir} with names: {expected}"
    )


# ===================================================================
# Volume cache (LRU)
# ===================================================================

class _VolumeCache:
    """LRU cache for loaded NIfTI volumes."""

    def __init__(self, max_items: int = 128):
        self.max_items = max_items
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def get(self, path: str) -> np.ndarray:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        volume = nib.load(path).get_fdata().astype(np.float32)
        self._cache[path] = volume
        self._cache.move_to_end(path)
        while len(self._cache) > self.max_items:
            self._cache.popitem(last=False)
        return volume

    def __len__(self) -> int:
        return len(self._cache)


# ===================================================================
# Processing helpers
# ===================================================================

def _crop_roi(vol: np.ndarray,
              sraw: int, eraw: int, scol: int, ecol: int,
              mask_start: int, mask_end: int,
              padding_mm: float,
              xy_spacing: float,
              slice_thick: float) -> np.ndarray:
    """Crop 3-D ROI with padding (in mm, converted to voxels).

    Parameters
    ----------
    vol : (Z, H, W) array
    sraw, eraw : row (H-axis) start/end of tumour bbox
    scol, ecol : col (W-axis) start/end of tumour bbox
    mask_start, mask_end : Z-slice start/end of tumour
    padding_mm : padding to add around the bbox in mm
    xy_spacing : in-plane pixel spacing in mm
    slice_thick : slice thickness in mm

    Returns
    -------
    Cropped sub-volume as np.ndarray.
    """
    Z, H, W = vol.shape

    pad_xy = int(np.ceil(padding_mm / xy_spacing)) if xy_spacing > 0 else 0
    pad_z = int(np.ceil(padding_mm / slice_thick)) if slice_thick > 0 else 0

    z0 = max(0, mask_start - pad_z)
    z1 = min(Z, mask_end + pad_z)
    r0 = max(0, sraw - pad_xy)
    r1 = min(H, eraw + pad_xy)
    c0 = max(0, scol - pad_xy)
    c1 = min(W, ecol + pad_xy)

    return vol[z0:z1, r0:r1, c0:c1].copy()


def _zscore_normalize(vol: np.ndarray) -> np.ndarray:
    """Per-patient Z-score normalisation: (x - mean) / (std + eps)."""
    mean = vol.mean()
    std = vol.std()
    return (vol - mean) / (std + 1e-8)


def _resize_volume(vol: np.ndarray,
                   target_d: int = 32,
                   target_h: int = 96,
                   target_w: int = 96) -> np.ndarray:
    """Resize a (D, H, W) volume to (target_d, target_h, target_w).

    - D: centre-crop or zero-pad to *target_d*.
    - H, W: bilinear interpolation to *target_h x target_w*.
    """
    D, H, W = vol.shape

    # --- D dimension: centre-crop or zero-pad ---
    if D > target_d:
        start = (D - target_d) // 2
        vol = vol[start:start + target_d]
    elif D < target_d:
        pad_before = (target_d - D) // 2
        pad_after = target_d - D - pad_before
        vol = np.pad(vol, ((pad_before, pad_after), (0, 0), (0, 0)),
                     mode="constant", constant_values=0)

    # --- H, W: bilinear interpolation ---
    # torch interpolate expects (N, C, H, W)
    t = torch.from_numpy(vol).float()  # (target_d, H, W)
    t = t.unsqueeze(1)  # (target_d, 1, H, W)  -- treat D as batch
    t = F.interpolate(t, size=(target_h, target_w), mode="bilinear",
                      align_corners=False)
    t = t.squeeze(1)  # (target_d, target_h, target_w)
    return t.numpy()


# ===================================================================
# Dataset
# ===================================================================

@dataclass
class DatasetConfig:
    """Configuration for :class:`BreastDCE4DDataset`."""
    target_d: int = 32
    target_h: int = 96
    target_w: int = 96
    padding_mm: float = 15.0
    cache_size: int = 128


class BreastDCE4DDataset(Dataset):
    """4-D breast DCE-MRI dataset.

    Each sample returns
    ------------------
    volume : (T=3, C=1, D, H, W) float32 tensor
    label  : pCR (0 or 1) or -1 for unlabelled patients
    pid    : patient ID string
    """

    def __init__(
        self,
        csv_path: str | Path,
        data_root: str | Path = "/home/w/wujia/BreastDCEDL/data",
        split: str | None = None,
        cfg: DatasetConfig | None = None,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.cfg = cfg or DatasetConfig()
        self.transform = transform

        data_root = Path(data_root)
        self.roots = DataRoots(
            spy1_dce_dir=data_root / "BreastDCEDL_ISPY1_min_crop" / "dce",
            spy2_dce_dir=data_root / "BreastDCEDL_ISPY2_min_crop" / "dce",
            duke_dce_dir=data_root / "BreastDCEDL_DUKE_min_crop" / "dce",
        )

        df = pd.read_csv(csv_path)

        # Optional split filtering: 0=train, 1=test, 2=val
        if split is not None:
            split_map = {"train": 0, "test": 1, "val": 2}
            code = split_map.get(split, split)
            df = df[df["test"] == float(code)].reset_index(drop=True)

        self.df = df
        self._cache = _VolumeCache(max_items=self.cfg.cache_size)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        pid = str(row["pid"])

        # Resolve file paths for 3 time-points
        acq_indices = [int(row["pre"]), int(row["post_early"]),
                       int(row["post_late"])]
        paths = [_resolve_dce_file(pid, ai, self.roots) for ai in acq_indices]

        # Load volumes via cache
        volumes = [self._cache.get(str(p)) for p in paths]

        # Crop parameters
        sraw = int(row["sraw"]); eraw = int(row["eraw"])
        scol = int(row["scol"]); ecol = int(row["ecol"])
        mask_start = int(row["mask_start"])
        mask_end = int(row["mask_end"])
        xy_spacing = float(row["xy_spacing"])
        slice_thick = float(row["slice_thick"])

        # 1. Crop ROI with padding for all timepoints
        cropped_vols = []
        for vol in volumes:
            cropped = _crop_roi(
                vol, sraw, eraw, scol, ecol,
                mask_start, mask_end,
                padding_mm=self.cfg.padding_mm,
                xy_spacing=xy_spacing,
                slice_thick=slice_thick,
            )
            cropped_vols.append(cropped)

        # 2. Joint Z-score normalisation across all timepoints
        #    (preserves inter-timepoint contrast for PK dynamics)
        all_voxels = np.concatenate([v.ravel() for v in cropped_vols])
        mean = float(all_voxels.mean())
        std = float(all_voxels.std())
        cropped_vols = [(v - mean) / (std + 1e-8) for v in cropped_vols]

        # 3. Resize to uniform grid
        processed = []
        for cropped in cropped_vols:
            resized = _resize_volume(
                cropped,
                target_d=self.cfg.target_d,
                target_h=self.cfg.target_h,
                target_w=self.cfg.target_w,
            )
            processed.append(resized)

        # Stack along T: list of (D,H,W) -> (T=3, 1, D, H, W)
        stacked = np.stack(processed, axis=0)[:, np.newaxis, ...]
        tensor = torch.from_numpy(stacked).float()  # (3, 1, D, H, W)

        # Apply augmentation if provided
        if self.transform is not None:
            tensor = self.transform(tensor)

        # Label: pCR (0/1) or -1 for unlabelled
        pcr = row.get("pCR", np.nan)
        if pd.isna(pcr):
            label = -1
        else:
            label = int(pcr)

        acq_times = torch.tensor(acq_indices, dtype=torch.float32)  # (3,) e.g., [0, 2, 6]
        return {"volume": tensor, "label": label, "pid": pid, "acq_times": acq_times}
