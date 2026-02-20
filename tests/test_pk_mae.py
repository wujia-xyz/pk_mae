"""Unit tests for PK-MAE pretrain model."""

import pytest
import torch
import pytorch_lightning as pl

from pk_mae.models.pk_mae import PKMAE


# Use small config for fast tests
@pytest.fixture
def model():
    """Create a small PKMAE model for testing."""
    return PKMAE(
        img_size=(32, 96, 96),
        in_chans=1,
        num_frames=3,
        tubelet_size=(8, 8, 8),
        encoder_embed_dim=384,
        encoder_depth=2,       # shallow for speed
        encoder_num_heads=6,
        decoder_embed_dim=192,
        decoder_depth=2,       # shallow for speed
        decoder_num_heads=3,
        mask_strategy="pk_default",
        lambda_t2=2.0,
    )


@pytest.fixture
def dummy_input():
    """(B=2, T=3, C=1, D=32, H=96, W=96)"""
    return torch.randn(2, 3, 1, 32, 96, 96)


# ------------------------------------------------------------------
# Shape tests
# ------------------------------------------------------------------

class TestForwardShapes:
    def test_forward_output_shapes(self, model, dummy_input):
        """Forward pass produces correct output shapes."""
        loss, pred, mask, loss_dict = model(dummy_input)

        B = dummy_input.shape[0]
        num_patches = 3 * 4 * 12 * 12  # T * gD * gH * gW = 1728
        patch_pixels = 8 * 8 * 8 * 1   # 512

        assert pred.shape == (B, num_patches, patch_pixels)
        assert mask.shape == (B, num_patches)
        assert loss.dim() == 0  # scalar

    def test_decoder_output_shape(self, model, dummy_input):
        """Decoder output matches (B, 1728, 512)."""
        loss, pred, mask, _ = model(dummy_input)
        assert pred.shape == (2, 1728, 512)


# ------------------------------------------------------------------
# Loss tests
# ------------------------------------------------------------------

class TestLoss:
    def test_loss_only_on_masked(self, model):
        """Loss should be 0 when no patches are masked."""
        B, N, P = 2, 1728, 512
        pred = torch.randn(B, N, P)
        target = torch.randn(B, N, P)
        mask = torch.zeros(B, N)  # nothing masked

        loss, loss_dict = model.compute_loss(pred, target, mask)
        assert loss.item() == 0.0
        assert loss_dict["loss_t01"].item() == 0.0
        assert loss_dict["loss_t2"].item() == 0.0

    def test_loss_nonzero_when_masked(self, model):
        """Loss should be > 0 when patches are masked and pred != target."""
        B, N, P = 2, 1728, 512
        pred = torch.randn(B, N, P)
        target = torch.randn(B, N, P)
        mask = torch.ones(B, N)  # everything masked

        loss, _ = model.compute_loss(pred, target, mask)
        assert loss.item() > 0.0

    def test_loss_t2_weighting(self, model):
        """T2 loss should be weighted by lambda_t2."""
        B, N, P = 2, 1728, 512
        ppf = model.patches_per_frame  # 576

        pred = torch.zeros(B, N, P)
        target = torch.ones(B, N, P)
        # Only mask T2 patches (last 576)
        mask = torch.zeros(B, N)
        mask[:, 2 * ppf:] = 1.0

        loss, loss_dict = model.compute_loss(pred, target, mask)
        # loss_t01 should be 0, loss_t2 should be 1.0 (MSE of 0 vs 1)
        assert loss_dict["loss_t01"].item() == pytest.approx(0.0)
        assert loss_dict["loss_t2"].item() == pytest.approx(1.0)
        # total = 0 + 2.0 * 1.0 = 2.0
        assert loss.item() == pytest.approx(2.0)


# ------------------------------------------------------------------
# Patchify / Unpatchify
# ------------------------------------------------------------------

class TestPatchify:
    def test_patchify_shape(self, model, dummy_input):
        """Patchify produces (B, 1728, 512)."""
        patches = model.patchify(dummy_input)
        assert patches.shape == (2, 1728, 512)

    def test_patchify_unpatchify_inverse(self, model, dummy_input):
        """Patchify and unpatchify should be inverse operations."""
        patches = model.patchify(dummy_input)
        reconstructed = model.unpatchify(patches)
        assert reconstructed.shape == dummy_input.shape
        assert torch.allclose(reconstructed, dummy_input, atol=1e-6)


# ------------------------------------------------------------------
# Lightning integration
# ------------------------------------------------------------------

class TestLightning:
    def test_training_step_returns_scalar(self, model, dummy_input):
        """training_step should return a scalar loss."""
        batch = {"volume": dummy_input, "label": 0, "pid": "test"}
        loss = model.training_step(batch, batch_idx=0)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_configure_optimizers(self, model):
        """configure_optimizers returns AdamW + CosineAnnealingWarmRestarts."""
        result = model.configure_optimizers()
        assert "optimizer" in result
        assert "lr_scheduler" in result

        opt = result["optimizer"]
        sched = result["lr_scheduler"]["scheduler"]

        assert isinstance(opt, torch.optim.AdamW)
        assert isinstance(
            sched, torch.optim.lr_scheduler.CosineAnnealingWarmRestarts
        )

    def test_validation_step(self, model, dummy_input):
        """validation_step should return a scalar loss."""
        batch = {"volume": dummy_input, "label": 0, "pid": "test"}
        loss = model.validation_step(batch, batch_idx=0)
        assert loss.dim() == 0
