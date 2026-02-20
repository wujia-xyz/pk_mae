"""Unit tests for pk_mae.models.vit_3d."""

import pytest
import torch

from pk_mae.models.vit_3d import (
    TubeletEmbed,
    ViT3DEncoder,
    build_4d_sinusoidal_pos_embed,
    get_sinusoidal_embed,
)

# ── Constants ────────────────────────────────────────────────────────────────

B = 2           # batch size (small for CPU tests)
T = 3           # temporal frames
C = 1           # channels
D, H, W = 32, 96, 96   # spatial dims
EMBED_DIM = 384
PATCHES_PER_FRAME = (D // 8) * (H // 8) * (W // 8)  # 4*12*12 = 576
TOTAL_PATCHES = T * PATCHES_PER_FRAME                 # 1728


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def dummy_input():
    return torch.randn(B, T, C, D, H, W)


@pytest.fixture
def encoder():
    return ViT3DEncoder(
        img_size=(D, H, W),
        in_chans=C,
        num_frames=T,
        tubelet_size=(8, 8, 8),
        embed_dim=EMBED_DIM,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
    )


# ── TubeletEmbed ─────────────────────────────────────────────────────────────

class TestTubeletEmbed:
    def test_output_shape(self, dummy_input):
        embed = TubeletEmbed(in_chans=C, embed_dim=EMBED_DIM, tubelet_dhw=(8, 8, 8))
        out = embed(dummy_input)
        assert out.shape == (B, TOTAL_PATCHES, EMBED_DIM)

    def test_different_tubelet_size(self):
        x = torch.randn(1, 2, 1, 16, 32, 32)
        embed = TubeletEmbed(in_chans=1, embed_dim=128, tubelet_dhw=(4, 8, 8))
        out = embed(x)
        ppf = (16 // 4) * (32 // 8) * (32 // 8)  # 4*4*4 = 64
        assert out.shape == (1, 2 * ppf, 128)


# ── Positional encoding ─────────────────────────────────────────────────────

class TestPositionalEncoding:
    def test_sinusoidal_shape(self):
        pe = get_sinusoidal_embed(100, 64)
        assert pe.shape == (100, 64)

    def test_4d_pos_embed_shape(self):
        pe = build_4d_sinusoidal_pos_embed(
            num_frames=T, grid_d=4, grid_h=12, grid_w=12, embed_dim=EMBED_DIM,
        )
        assert pe.shape == (1, TOTAL_PATCHES, EMBED_DIM)

    def test_pos_embed_deterministic(self):
        pe1 = build_4d_sinusoidal_pos_embed(T, 4, 12, 12, EMBED_DIM)
        pe2 = build_4d_sinusoidal_pos_embed(T, 4, 12, 12, EMBED_DIM)
        assert torch.equal(pe1, pe2)

    def test_pos_embed_registered_as_buffer(self, encoder):
        assert hasattr(encoder, "pos_embed")
        assert encoder.pos_embed.shape == (1, TOTAL_PATCHES, EMBED_DIM)
        # Buffer should not be in parameters (not learnable)
        param_names = {n for n, _ in encoder.named_parameters()}
        assert "pos_embed" not in param_names


# ── ViT3DEncoder forward ────────────────────────────────────────────────────

class TestViT3DEncoderForward:
    def test_forward_output_shape(self, encoder, dummy_input):
        with torch.no_grad():
            out = encoder(dummy_input)
        assert out.shape == (B, TOTAL_PATCHES, EMBED_DIM)

    def test_forward_encoder_output_shape(self, encoder, dummy_input):
        num_visible = 1065
        ids_keep = torch.stack([
            torch.randperm(TOTAL_PATCHES)[:num_visible] for _ in range(B)
        ])
        with torch.no_grad():
            out = encoder.forward_encoder(dummy_input, ids_keep)
        assert out.shape == (B, num_visible, EMBED_DIM)

    def test_forward_encoder_fewer_visible(self, encoder, dummy_input):
        num_visible = 200
        ids_keep = torch.stack([
            torch.randperm(TOTAL_PATCHES)[:num_visible] for _ in range(B)
        ])
        with torch.no_grad():
            out = encoder.forward_encoder(dummy_input, ids_keep)
        assert out.shape == (B, num_visible, EMBED_DIM)


# ── Parameter count ──────────────────────────────────────────────────────────

class TestParameterCount:
    def test_vit_small_param_count(self, encoder):
        total = sum(p.numel() for p in encoder.parameters())
        # ViT-Small should be approximately 22M params
        assert 20_000_000 < total < 25_000_000, (
            f"Expected ~22M params, got {total / 1e6:.1f}M"
        )
