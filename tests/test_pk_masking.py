"""Unit tests for pk_mae.models.pk_masking."""

import pytest
import torch

from pk_mae.models.pk_masking import (
    STRATEGIES,
    generate_pk_mask,
    generate_tube_mask,
    get_mask_strategy,
)

# ── Fixtures ──────────────────────────────────────────────────────────────

DEVICE = "cpu"
B = 4           # batch size
N = 576         # patches per frame  (4*12*12)
T = 3           # frames
TN = T * N      # total patches

# Strategies that return a mask_ratios tuple (exclude special entries like pk_guided)
RATIO_STRATEGIES = [k for k, v in STRATEGIES.items() if v is not None]


# ── get_mask_strategy ─────────────────────────────────────────────────────

class TestGetMaskStrategy:
    def test_known_strategies(self):
        for name, expected in STRATEGIES.items():
            assert get_mask_strategy(name) == expected

    def test_unknown_raises(self):
        with pytest.raises(KeyError):
            get_mask_strategy("nonexistent")


# ── generate_pk_mask  ─────────────────────────────────────────────────────

class TestGeneratePkMask:
    @pytest.mark.parametrize("name", RATIO_STRATEGIES)
    def test_output_shapes(self, name):
        ratios = get_mask_strategy(name)
        mask, ids_keep, ids_restore = generate_pk_mask(
            B, N, T, ratios, device=DEVICE
        )
        assert mask.shape == (B, TN)
        assert ids_restore.shape == (B, TN)
        # ids_keep length = total visible tokens
        expected_visible = sum(
            max(round(N * (1.0 - r)), 0) for r in ratios
        )
        assert ids_keep.shape == (B, expected_visible)

    @pytest.mark.parametrize("name", RATIO_STRATEGIES)
    def test_mask_ratios_approx(self, name):
        ratios = get_mask_strategy(name)
        mask, _, _ = generate_pk_mask(B, N, T, ratios, device=DEVICE)
        for t_idx, r in enumerate(ratios):
            frame_mask = mask[:, t_idx * N : (t_idx + 1) * N]
            actual = frame_mask.float().mean().item()
            assert abs(actual - r) < 0.02, (
                f"Frame {t_idx}: expected ~{r}, got {actual}"
            )

    def test_ids_restore_reconstructs_order(self):
        """Gathering visible tokens then restoring must round-trip."""
        ratios = (0.15, 0.15, 0.85)
        mask, ids_keep, ids_restore = generate_pk_mask(
            B, N, T, ratios, device=DEVICE
        )
        nv = ids_keep.shape[1]
        nm = TN - nv

        # Simulate encoder: gather visible tokens from a dummy sequence
        dummy = torch.arange(TN).unsqueeze(0).expand(B, -1).float()
        visible = torch.gather(dummy, 1, ids_keep)  # (B, nv)

        # Simulate decoder: append mask tokens, then unshuffle
        mask_tokens = torch.full((B, nm), -1.0)
        full = torch.cat([visible, mask_tokens], dim=1)  # (B, TN)
        restored = torch.gather(full, 1, ids_restore)    # (B, TN)

        # Visible positions should be back in their original place
        vis_mask = (mask == 0)  # (B, TN)
        for b in range(B):
            orig_vals = dummy[b][vis_mask[b]]
            rest_vals = restored[b][vis_mask[b]]
            assert torch.allclose(orig_vals, rest_vals)

    def test_different_batches_get_different_masks(self):
        ratios = (0.15, 0.15, 0.85)
        mask, _, _ = generate_pk_mask(B, N, T, ratios, device=DEVICE)
        # With high probability, not all batch elements are identical
        assert not torch.all(mask[0] == mask[1])

    def test_mask_ratio_zero_all_visible(self):
        mask, ids_keep, ids_restore = generate_pk_mask(
            B, N, T, (0.0, 0.0, 0.0), device=DEVICE
        )
        assert mask.sum().item() == 0
        assert ids_keep.shape[1] == TN

    def test_mask_ratio_one_all_masked(self):
        mask, ids_keep, ids_restore = generate_pk_mask(
            B, N, T, (1.0, 1.0, 1.0), device=DEVICE
        )
        assert mask.sum().item() == B * TN
        assert ids_keep.shape[1] == 0


# ── generate_tube_mask ────────────────────────────────────────────────────

class TestGenerateTubeMask:
    def test_output_shapes(self):
        mask, ids_keep, ids_restore = generate_tube_mask(
            B, N, T, 0.75, device=DEVICE
        )
        assert mask.shape == (B, TN)
        assert ids_restore.shape == (B, TN)
        expected_visible = max(round(N * 0.25), 0) * T
        assert ids_keep.shape == (B, expected_visible)

    def test_spatial_mask_identical_across_frames(self):
        mask, _, _ = generate_tube_mask(B, N, T, 0.75, device=DEVICE)
        frame0 = mask[:, :N]
        for t_idx in range(1, T):
            frame_t = mask[:, t_idx * N : (t_idx + 1) * N]
            assert torch.equal(frame0, frame_t), (
                f"Frame {t_idx} spatial mask differs from frame 0"
            )

    def test_mask_ratio_approx(self):
        mask, _, _ = generate_tube_mask(B, N, T, 0.75, device=DEVICE)
        actual = mask.float().mean().item()
        assert abs(actual - 0.75) < 0.02

    def test_ids_restore_reconstructs_order(self):
        mask, ids_keep, ids_restore = generate_tube_mask(
            B, N, T, 0.75, device=DEVICE
        )
        nv = ids_keep.shape[1]
        nm = TN - nv

        dummy = torch.arange(TN).unsqueeze(0).expand(B, -1).float()
        visible = torch.gather(dummy, 1, ids_keep)
        mask_tokens = torch.full((B, nm), -1.0)
        full = torch.cat([visible, mask_tokens], dim=1)
        restored = torch.gather(full, 1, ids_restore)

        vis_mask = (mask == 0)
        for b in range(B):
            orig_vals = dummy[b][vis_mask[b]]
            rest_vals = restored[b][vis_mask[b]]
            assert torch.allclose(orig_vals, rest_vals)

    def test_tube_edge_zero(self):
        mask, ids_keep, _ = generate_tube_mask(
            B, N, T, 0.0, device=DEVICE
        )
        assert mask.sum().item() == 0
        assert ids_keep.shape[1] == TN

    def test_tube_edge_one(self):
        mask, ids_keep, _ = generate_tube_mask(
            B, N, T, 1.0, device=DEVICE
        )
        assert mask.sum().item() == B * TN
        assert ids_keep.shape[1] == 0
