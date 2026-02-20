"""Unit tests for the 4D dataset and 3D transforms.

Creates synthetic NIfTI data in a temporary directory to test the full
data-loading pipeline without requiring real patient data.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch

# Modules under test
from pk_mae.data.dataset_4d import (
    BreastDCE4DDataset,
    DatasetConfig,
    _VolumeCache,
    _crop_roi,
    _resize_volume,
    _zscore_normalize,
)
from pk_mae.data.transforms_3d import (
    Compose3D,
    RandomFlip3D,
    RandomGaussianNoise,
    RandomRotate3D,
    finetune_augmentation,
    pretrain_augmentation,
)


# ===================================================================
# Fixtures
# ===================================================================

def _make_nifti(path: Path, shape: tuple[int, ...] = (30, 256, 256),
                value: float | None = None) -> None:
    """Write a synthetic NIfTI file."""
    rng = np.random.default_rng(42)
    data = rng.standard_normal(shape).astype(np.float64) if value is None \
        else np.full(shape, value, dtype=np.float64)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    nib.save(img, str(path))


@pytest.fixture(scope="module")
def synthetic_data():
    """Create a temporary directory with synthetic NIfTI files and CSV."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create directory structure
        spy2_dir = tmpdir / "data" / "BreastDCEDL_ISPY2_min_crop" / "dce"
        duke_dir = tmpdir / "data" / "BreastDCEDL_DUKE_min_crop" / "dce"
        spy1_dir = tmpdir / "data" / "BreastDCEDL_ISPY1_min_crop" / "dce"
        for d in [spy2_dir, duke_dir, spy1_dir]:
            d.mkdir(parents=True)

        # --- Patient 1: labelled spy2 (pCR=1, test=0 -> train) ---
        pid1 = "ACRIN-6698-999001"
        for acq in [0, 2, 6]:
            fname = f"{pid1}_spy2_vis1_dce_aqc_{acq}.nii.gz"
            _make_nifti(spy2_dir / fname, shape=(30, 256, 256))

        # --- Patient 2: unlabelled duke (pCR=NaN, test=NaN) ---
        pid2 = "Breast_MRI_900"
        for acq in [0, 1, 3]:
            fname = f"{pid2}_duke_dce_aqc_{acq}.nii.gz"
            _make_nifti(duke_dir / fname, shape=(40, 256, 256))

        # --- Patient 3: labelled spy1 (pCR=0, test=1 -> test) ---
        pid3 = "ISPY1_5001"
        for acq in [0, 1, 4]:
            fname = f"{pid3}_spy1_vis1_dce_aqc_{acq}.nii.gz"
            _make_nifti(spy1_dir / fname, shape=(26, 256, 256))

        # Build CSV
        rows = [
            {
                "pid": pid1, "pCR": 1.0,
                "n_xy": 256, "n_z": 30, "n_times": 8,
                "pre": 0, "post_early": 2, "post_late": 6,
                "slice_thick": 2.0, "xy_spacing": 0.6,
                "mask_start": 5, "mask_end": 25,
                "sraw": 100, "eraw": 150, "scol": 110, "ecol": 170,
                "tum_vol": 1000.0, "dataset": "spy2", "test": 0.0,
            },
            {
                "pid": pid2, "pCR": np.nan,
                "n_xy": 256, "n_z": 40, "n_times": 5,
                "pre": 0, "post_early": 1, "post_late": 3,
                "slice_thick": 2.5, "xy_spacing": 0.7,
                "mask_start": 8, "mask_end": 35,
                "sraw": 80, "eraw": 180, "scol": 90, "ecol": 200,
                "tum_vol": 2000.0, "dataset": "duke", "test": np.nan,
            },
            {
                "pid": pid3, "pCR": 0.0,
                "n_xy": 256, "n_z": 26, "n_times": 6,
                "pre": 0, "post_early": 1, "post_late": 4,
                "slice_thick": 2.0, "xy_spacing": 0.58,
                "mask_start": 3, "mask_end": 22,
                "sraw": 120, "eraw": 160, "scol": 100, "ecol": 155,
                "tum_vol": 500.0, "dataset": "spy1", "test": 1.0,
            },
        ]
        df = pd.DataFrame(rows)
        csv_path = tmpdir / "metadata.csv"
        df.to_csv(csv_path, index=False)

        yield {
            "tmpdir": tmpdir,
            "csv_path": csv_path,
            "data_root": tmpdir / "data",
            "pids": [pid1, pid2, pid3],
        }


# ===================================================================
# Tests: Volume shape
# ===================================================================

class TestVolumeShape:
    def test_output_shape(self, synthetic_data):
        ds = BreastDCE4DDataset(
            csv_path=synthetic_data["csv_path"],
            data_root=synthetic_data["data_root"],
        )
        sample = ds[0]
        vol = sample["volume"]
        assert vol.shape == (3, 1, 32, 96, 96), f"Got {vol.shape}"
        assert vol.dtype == torch.float32

    def test_all_patients_shape(self, synthetic_data):
        ds = BreastDCE4DDataset(
            csv_path=synthetic_data["csv_path"],
            data_root=synthetic_data["data_root"],
        )
        for i in range(len(ds)):
            sample = ds[i]
            assert sample["volume"].shape == (3, 1, 32, 96, 96)


# ===================================================================
# Tests: Z-score normalisation
# ===================================================================

class TestZScoreNormalization:
    def test_zscore_basic(self):
        rng = np.random.default_rng(0)
        vol = rng.standard_normal((20, 50, 50)).astype(np.float32) * 100 + 500
        normed = _zscore_normalize(vol)
        assert abs(normed.mean()) < 0.1
        assert abs(normed.std() - 1.0) < 0.1

    def test_zscore_constant_volume(self):
        vol = np.ones((10, 10, 10), dtype=np.float32) * 42.0
        normed = _zscore_normalize(vol)
        # All values should be ~0 (constant - mean = 0)
        assert np.allclose(normed, 0.0, atol=1e-5)


# ===================================================================
# Tests: Unlabelled patients
# ===================================================================

class TestUnlabelledPatients:
    def test_unlabelled_returns_minus_one(self, synthetic_data):
        ds = BreastDCE4DDataset(
            csv_path=synthetic_data["csv_path"],
            data_root=synthetic_data["data_root"],
        )
        # Patient 2 (index 1) is unlabelled
        sample = ds[1]
        assert sample["label"] == -1
        assert sample["pid"] == synthetic_data["pids"][1]

    def test_labelled_returns_correct_label(self, synthetic_data):
        ds = BreastDCE4DDataset(
            csv_path=synthetic_data["csv_path"],
            data_root=synthetic_data["data_root"],
        )
        # Patient 1 (index 0): pCR=1
        assert ds[0]["label"] == 1
        # Patient 3 (index 2): pCR=0
        assert ds[2]["label"] == 0


# ===================================================================
# Tests: Transforms
# ===================================================================

class TestTransforms:
    def test_flip_changes_tensor(self):
        torch.manual_seed(0)
        x = torch.randn(3, 1, 32, 96, 96)
        flip = RandomFlip3D(axes=(1, 2), p=1.0)  # always flip
        y = flip(x)
        # At least one axis should be flipped
        assert not torch.equal(x, y)

    def test_noise_adds_perturbation(self):
        x = torch.zeros(3, 1, 32, 96, 96)
        noise = RandomGaussianNoise(std=0.1)
        y = noise(x)
        assert y.std() > 0.05

    def test_rotate_preserves_shape(self):
        x = torch.randn(3, 1, 32, 96, 96)
        rot = RandomRotate3D(degrees=15, axes=(1, 2))
        y = rot(x)
        assert y.shape == x.shape

    def test_pretrain_augmentation_pipeline(self):
        aug = pretrain_augmentation()
        x = torch.randn(3, 1, 32, 96, 96)
        y = aug(x)
        assert y.shape == x.shape

    def test_finetune_augmentation_pipeline(self):
        aug = finetune_augmentation()
        x = torch.randn(3, 1, 32, 96, 96)
        y = aug(x)
        assert y.shape == x.shape

    def test_transform_applied_in_dataset(self, synthetic_data):
        call_count = {"n": 0}

        def counting_transform(x):
            call_count["n"] += 1
            return x

        ds = BreastDCE4DDataset(
            csv_path=synthetic_data["csv_path"],
            data_root=synthetic_data["data_root"],
            transform=counting_transform,
        )
        _ = ds[0]
        assert call_count["n"] == 1


# ===================================================================
# Tests: LRU cache
# ===================================================================

class TestVolumeCache:
    def test_cache_returns_same_array(self, synthetic_data):
        ds = BreastDCE4DDataset(
            csv_path=synthetic_data["csv_path"],
            data_root=synthetic_data["data_root"],
        )
        # Access same patient twice; cache should be populated
        _ = ds[0]
        cache_len_after_first = len(ds._cache)
        _ = ds[0]
        cache_len_after_second = len(ds._cache)
        # Cache size should not grow on second access
        assert cache_len_after_first == cache_len_after_second

    def test_cache_eviction(self):
        cache = _VolumeCache(max_items=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = []
            for i in range(3):
                p = Path(tmpdir) / f"vol_{i}.nii.gz"
                _make_nifti(p, shape=(5, 10, 10))
                paths.append(str(p))

            cache.get(paths[0])
            cache.get(paths[1])
            assert len(cache) == 2

            cache.get(paths[2])
            assert len(cache) == 2  # oldest evicted


# ===================================================================
# Tests: Resize volume
# ===================================================================

class TestResizeVolume:
    def test_pad_small_depth(self):
        vol = np.ones((10, 50, 50), dtype=np.float32)
        out = _resize_volume(vol, target_d=32, target_h=96, target_w=96)
        assert out.shape == (32, 96, 96)

    def test_crop_large_depth(self):
        vol = np.ones((50, 50, 50), dtype=np.float32)
        out = _resize_volume(vol, target_d=32, target_h=96, target_w=96)
        assert out.shape == (32, 96, 96)

    def test_exact_depth(self):
        vol = np.ones((32, 50, 50), dtype=np.float32)
        out = _resize_volume(vol, target_d=32, target_h=96, target_w=96)
        assert out.shape == (32, 96, 96)


# ===================================================================
# Tests: Split filtering
# ===================================================================

class TestSplitFiltering:
    def test_train_split(self, synthetic_data):
        ds = BreastDCE4DDataset(
            csv_path=synthetic_data["csv_path"],
            data_root=synthetic_data["data_root"],
            split="train",
        )
        assert len(ds) == 1
        assert ds[0]["pid"] == synthetic_data["pids"][0]

    def test_test_split(self, synthetic_data):
        ds = BreastDCE4DDataset(
            csv_path=synthetic_data["csv_path"],
            data_root=synthetic_data["data_root"],
            split="test",
        )
        assert len(ds) == 1
        assert ds[0]["pid"] == synthetic_data["pids"][2]
