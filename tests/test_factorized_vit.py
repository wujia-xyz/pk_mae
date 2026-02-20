"""Unit tests for factorized ST attention and physics-aware PE in vit_3d."""

import pytest
import torch

from pk_mae.models.vit_3d import (
    FactorizedSTBlock,
    ViT3DEncoder,
    build_4d_sinusoidal_pos_embed,
    build_physics_aware_pos_embed,
)

# ── Constants ────────────────────────────────────────────────────────────────

B = 2
T = 3
C = 1
D, H, W = 32, 96, 96
EMBED_DIM = 384
NUM_HEADS = 6
PATCHES_PER_FRAME = (D // 8) * (H // 8) * (W // 8)  # 576
TOTAL_PATCHES = T * PATCHES_PER_FRAME                 # 1728


# ── Physics-aware Positional Encoding ────────────────────────────────────────

class TestPhysicsAwarePE:
    def test_shape_matches_standard(self):
        """Physics-aware PE shape must match standard PE shape."""
        std = build_4d_sinusoidal_pos_embed(T, 4, 12, 12, EMBED_DIM)
        phys = build_physics_aware_pos_embed(
            torch.tensor([0.0, 2.0, 6.0]), 4, 12, 12, EMBED_DIM,
        )
        assert phys.shape == std.shape

    def test_changes_with_different_times(self):
        """Different time_values must produce different encodings."""
        pe1 = build_physics_aware_pos_embed(
            torch.tensor([0.0, 2.0, 6.0]), 4, 12, 12, EMBED_DIM,
        )
        pe2 = build_physics_aware_pos_embed(
            torch.tensor([0.0, 1.0, 3.0]), 4, 12, 12, EMBED_DIM,
        )
        assert not torch.equal(pe1, pe2)

    def test_integer_times_match_standard(self):
        """With integer time values 0,1,2 the result should match standard PE."""
        std = build_4d_sinusoidal_pos_embed(T, 4, 12, 12, EMBED_DIM)
        phys = build_physics_aware_pos_embed(
            torch.tensor([0.0, 1.0, 2.0]), 4, 12, 12, EMBED_DIM,
        )
        assert torch.allclose(std, phys, atol=1e-6)

    def test_deterministic(self):
        tv = torch.tensor([0.0, 2.0, 6.0])
        pe1 = build_physics_aware_pos_embed(tv, 4, 12, 12, EMBED_DIM)
        pe2 = build_physics_aware_pos_embed(tv, 4, 12, 12, EMBED_DIM)
        assert torch.equal(pe1, pe2)


# ── FactorizedSTBlock ────────────────────────────────────────────────────────

class TestFactorizedSTBlock:
    @pytest.fixture
    def block(self):
        return FactorizedSTBlock(
            dim=EMBED_DIM,
            num_heads=NUM_HEADS,
            mlp_ratio=4.0,
            num_frames=T,
            num_patches_per_frame=PATCHES_PER_FRAME,
        )

    def test_output_shape(self, block):
        x = torch.randn(B, TOTAL_PATCHES, EMBED_DIM)
        with torch.no_grad():
            out = block(x)
        assert out.shape == (B, TOTAL_PATCHES, EMBED_DIM)

    def test_forward_flat_shape(self, block):
        """forward_flat should accept arbitrary sequence length."""
        num_visible = 1065
        x = torch.randn(B, num_visible, EMBED_DIM)
        with torch.no_grad():
            out = block.forward_flat(x)
        assert out.shape == (B, num_visible, EMBED_DIM)

    def test_forward_flat_same_shape_as_forward(self, block):
        """Both paths produce the same output shape for full-length input."""
        x = torch.randn(B, TOTAL_PATCHES, EMBED_DIM)
        with torch.no_grad():
            out_fact = block(x)
            out_flat = block.forward_flat(x)
        assert out_fact.shape == out_flat.shape


# ── ViT3DEncoder with factorized=True ────────────────────────────────────────

class TestViT3DEncoderFactorized:
    @pytest.fixture
    def dummy_input(self):
        return torch.randn(B, T, C, D, H, W)

    @pytest.fixture
    def encoder_factorized(self):
        return ViT3DEncoder(
            img_size=(D, H, W),
            in_chans=C,
            num_frames=T,
            tubelet_size=(8, 8, 8),
            embed_dim=EMBED_DIM,
            depth=2,  # shallow for speed
            num_heads=NUM_HEADS,
            factorized=True,
        )

    @pytest.fixture
    def encoder_physics(self):
        return ViT3DEncoder(
            img_size=(D, H, W),
            in_chans=C,
            num_frames=T,
            tubelet_size=(8, 8, 8),
            embed_dim=EMBED_DIM,
            depth=2,
            num_heads=NUM_HEADS,
            factorized=True,
            time_values=(0.0, 2.0, 6.0),
        )

    def test_forward_shape(self, encoder_factorized, dummy_input):
        with torch.no_grad():
            out = encoder_factorized(dummy_input)
        assert out.shape == (B, TOTAL_PATCHES, EMBED_DIM)

    def test_forward_encoder_shape(self, encoder_factorized, dummy_input):
        """forward_encoder with factorized blocks uses forward_flat."""
        num_visible = 1065
        ids_keep = torch.stack([
            torch.randperm(TOTAL_PATCHES)[:num_visible] for _ in range(B)
        ])
        with torch.no_grad():
            out = encoder_factorized.forward_encoder(dummy_input, ids_keep)
        assert out.shape == (B, num_visible, EMBED_DIM)

    def test_physics_pe_registered(self, encoder_physics):
        assert encoder_physics.pos_embed.shape == (1, TOTAL_PATCHES, EMBED_DIM)

    def test_factorized_flag_stored(self, encoder_factorized):
        assert encoder_factorized.factorized is True

    def test_blocks_are_factorized(self, encoder_factorized):
        for blk in encoder_factorized.blocks:
            assert isinstance(blk, FactorizedSTBlock)


# ── Backward compatibility ───────────────────────────────────────────────────

class TestBackwardCompatibility:
    def test_default_not_factorized(self):
        enc = ViT3DEncoder(
            img_size=(D, H, W), in_chans=C, num_frames=T,
            embed_dim=EMBED_DIM, depth=2, num_heads=NUM_HEADS,
        )
        assert enc.factorized is False
        for blk in enc.blocks:
            assert not isinstance(blk, FactorizedSTBlock)

    def test_default_forward_unchanged(self):
        enc = ViT3DEncoder(
            img_size=(D, H, W), in_chans=C, num_frames=T,
            embed_dim=EMBED_DIM, depth=2, num_heads=NUM_HEADS,
        )
        x = torch.randn(B, T, C, D, H, W)
        with torch.no_grad():
            out = enc(x)
        assert out.shape == (B, TOTAL_PATCHES, EMBED_DIM)
