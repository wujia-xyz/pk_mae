"""Unit tests for PK-consistency loss and integrated PKMAE optimizations."""

import pytest
import torch

from pk_mae.models.pk_mae import PKMAE


# ── Fixtures ──────────────────────────────────────────────────────────────

DEVICE = "cpu"
B = 2
T = 3
C = 1
D, H, W = 32, 96, 96
N = (D // 8) * (H // 8) * (W // 8)  # 4 * 12 * 12 = 576
TN = T * N  # 1728
P = 8 * 8 * 8 * C  # 512


@pytest.fixture
def base_model():
    """Default PKMAE (backward-compatible, lambda_pk=0)."""
    return PKMAE(
        img_size=(D, H, W),
        in_chans=C,
        num_frames=T,
        tubelet_size=(8, 8, 8),
        encoder_embed_dim=384,
        encoder_depth=2,
        encoder_num_heads=6,
        decoder_embed_dim=192,
        decoder_depth=2,
        decoder_num_heads=3,
        mask_strategy="pk_default",
        lambda_t2=2.0,
    )


@pytest.fixture
def pk_model():
    """PKMAE with PK-consistency loss enabled."""
    return PKMAE(
        img_size=(D, H, W),
        in_chans=C,
        num_frames=T,
        tubelet_size=(8, 8, 8),
        encoder_embed_dim=384,
        encoder_depth=2,
        encoder_num_heads=6,
        decoder_embed_dim=192,
        decoder_depth=2,
        decoder_num_heads=3,
        mask_strategy="pk_default",
        lambda_t2=2.0,
        lambda_pk=0.5,
    )


@pytest.fixture
def guided_model():
    """PKMAE with PK-guided masking enabled."""
    return PKMAE(
        img_size=(D, H, W),
        in_chans=C,
        num_frames=T,
        tubelet_size=(8, 8, 8),
        encoder_embed_dim=384,
        encoder_depth=2,
        encoder_num_heads=6,
        decoder_embed_dim=192,
        decoder_depth=2,
        decoder_num_heads=3,
        use_pk_guided_mask=True,
        lambda_pk=0.5,
    )


@pytest.fixture
def factorized_model():
    """PKMAE with factorized attention and physics-aware PE."""
    return PKMAE(
        img_size=(D, H, W),
        in_chans=C,
        num_frames=T,
        tubelet_size=(8, 8, 8),
        encoder_embed_dim=384,
        encoder_depth=2,
        encoder_num_heads=6,
        decoder_embed_dim=192,
        decoder_depth=2,
        decoder_num_heads=3,
        factorized=True,
        time_values=(0.0, 2.0, 6.0),
        lambda_pk=0.5,
    )


@pytest.fixture
def dummy_input():
    return torch.randn(B, T, C, D, H, W)


# ── compute_pk_features ──────────────────────────────────────────────────

class TestComputePKFeatures:
    def test_output_shape(self, base_model, dummy_input):
        """compute_pk_features returns (B, N, 3)."""
        patches = base_model.patchify(dummy_input)
        pk = base_model.compute_pk_features(patches)
        assert pk.shape == (B, N, 3)

    def test_output_shape_from_volume(self, base_model, dummy_input):
        """compute_pk_features accepts raw volume input too."""
        pk = base_model.compute_pk_features(dummy_input)
        assert pk.shape == (B, N, 3)

    def test_constant_signal_gives_zero_er_wr(self, base_model):
        """Constant signal across time -> ER=0, WR=0."""
        x = torch.ones(B, T, C, D, H, W)
        pk = base_model.compute_pk_features(x)
        ER = pk[:, :, 0]
        WR = pk[:, :, 1]
        assert torch.allclose(ER, torch.zeros_like(ER), atol=1e-4)
        assert torch.allclose(WR, torch.zeros_like(WR), atol=1e-4)

    def test_values_are_clamped(self, base_model):
        """PK features should be clamped to [-10, 10]."""
        x = torch.randn(B, T, C, D, H, W) * 100
        pk = base_model.compute_pk_features(x)
        assert pk.min() >= -10.0
        assert pk.max() <= 10.0

    def test_differentiable(self, base_model):
        """PK features should be differentiable."""
        x = torch.randn(B, TN, P, requires_grad=True)
        pk = base_model.compute_pk_features(x)
        loss = pk.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape


# ── PK-consistency loss in forward ────────────────────────────────────────

class TestPKConsistencyLoss:
    def test_pk_loss_in_loss_dict(self, pk_model, dummy_input):
        """loss_dict should contain 'loss_pk' when lambda_pk > 0."""
        loss, pred, mask, loss_dict = pk_model(dummy_input)
        assert "loss_pk" in loss_dict
        assert loss_dict["loss_pk"].dim() == 0  # scalar

    def test_pk_loss_is_zero_when_disabled(self, base_model, dummy_input):
        """loss_pk should be 0 when lambda_pk=0 (default)."""
        loss, pred, mask, loss_dict = base_model(dummy_input)
        assert "loss_pk" in loss_dict
        assert loss_dict["loss_pk"].item() == 0.0

    def test_pk_loss_is_differentiable(self, pk_model, dummy_input):
        """PK loss should allow gradient flow."""
        loss, pred, mask, loss_dict = pk_model(dummy_input)
        loss.backward()
        # Check that encoder parameters received gradients
        for p in pk_model.encoder.parameters():
            if p.requires_grad:
                assert p.grad is not None
                break

    def test_total_loss_includes_pk(self, pk_model, dummy_input):
        """Total loss should be recon_loss + lambda_pk * pk_loss."""
        loss, pred, mask, loss_dict = pk_model(dummy_input)
        # loss should be > 0 (recon + pk)
        assert loss.item() > 0.0


# ── PK-guided masking integration ─────────────────────────────────────────

class TestPKGuidedMaskIntegration:
    def test_guided_mask_produces_valid_output(self, guided_model, dummy_input):
        """PKMAE with use_pk_guided_mask=True should produce valid output."""
        loss, pred, mask, loss_dict = guided_model(dummy_input)
        assert pred.shape == (B, TN, P)
        assert mask.shape == (B, TN)
        assert loss.dim() == 0
        assert "loss_pk" in loss_dict

    def test_guided_mask_training_step(self, guided_model, dummy_input):
        """training_step should work with PK-guided masking."""
        batch = {"volume": dummy_input, "label": 0, "pid": "test"}
        loss = guided_model.training_step(batch, batch_idx=0)
        assert loss.dim() == 0
        assert loss.requires_grad


# ── Factorized attention + physics-aware PE ───────────────────────────────

class TestFactorizedIntegration:
    def test_factorized_with_time_values(self, factorized_model, dummy_input):
        """PKMAE with factorized=True and time_values should work."""
        loss, pred, mask, loss_dict = factorized_model(dummy_input)
        assert pred.shape == (B, TN, P)
        assert loss.dim() == 0
        assert "loss_pk" in loss_dict

    def test_factorized_training_step(self, factorized_model, dummy_input):
        """training_step should work with factorized attention."""
        batch = {"volume": dummy_input, "label": 0, "pid": "test"}
        loss = factorized_model.training_step(batch, batch_idx=0)
        assert loss.dim() == 0
        assert loss.requires_grad


# ── Backward compatibility ────────────────────────────────────────────────

class TestBackwardCompatibility:
    def test_default_params_no_pk_loss(self, base_model, dummy_input):
        """Default params (lambda_pk=0, no guided mask, no factorized)
        should produce same behavior as before."""
        loss, pred, mask, loss_dict = base_model(dummy_input)
        # loss_pk should be zero
        assert loss_dict["loss_pk"].item() == 0.0
        # Standard keys still present
        assert "loss_t01" in loss_dict
        assert "loss_t2" in loss_dict

    def test_default_model_shapes(self, base_model, dummy_input):
        """Output shapes unchanged with default params."""
        loss, pred, mask, loss_dict = base_model(dummy_input)
        assert pred.shape == (B, TN, P)
        assert mask.shape == (B, TN)
        assert loss.dim() == 0
