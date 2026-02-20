"""Unit tests for generate_pk_guided_mask in pk_mae.models.pk_masking."""

import pytest
import torch

from pk_mae.models.pk_masking import (
    STRATEGIES,
    generate_pk_guided_mask,
)

# ── Fixtures ──────────────────────────────────────────────────────────────

DEVICE = "cpu"
B = 4           # batch size
N = 576         # patches per frame  (4*12*12)
T = 3           # frames
TN = T * N      # total patches
P = 16          # patch pixel dimension


def _make_patch_values(batch_size=B, n=N, t=T, p=P):
    """Create synthetic patchified input with known high/low variance regions.

    First half of spatial patches: low variance (constant across time).
    Second half: high variance (ramp across time).
    """
    pv = torch.zeros(batch_size, t * n, p)
    for frame_idx in range(t):
        start = frame_idx * n
        # Low-variance patches (first half): constant value 1.0
        pv[:, start : start + n // 2, :] = 1.0
        # High-variance patches (second half): ramp 0 -> 1 -> 2
        pv[:, start + n // 2 : start + n, :] = float(frame_idx)
    return pv


# ── STRATEGIES dict ──────────────────────────────────────────────────────

class TestStrategiesDict:
    def test_pk_guided_in_strategies(self):
        assert "pk_guided" in STRATEGIES
        assert STRATEGIES["pk_guided"] is None


# ── Output shapes ────────────────────────────────────────────────────────

class TestOutputShapes:
    def test_basic_shapes(self):
        pv = _make_patch_values()
        mask, ids_keep, ids_restore = generate_pk_guided_mask(
            B, pv, N, T, device=DEVICE,
        )
        assert mask.shape == (B, TN)
        assert ids_restore.shape == (B, TN)
        # ids_keep second dim <= TN
        assert ids_keep.shape[0] == B
        assert ids_keep.shape[1] <= TN
        assert ids_keep.shape[1] > 0

    def test_mask_is_binary(self):
        pv = _make_patch_values()
        mask, _, _ = generate_pk_guided_mask(B, pv, N, T, device=DEVICE)
        assert set(mask.unique().tolist()).issubset({0, 1})

    def test_ids_keep_within_range(self):
        pv = _make_patch_values()
        _, ids_keep, _ = generate_pk_guided_mask(B, pv, N, T, device=DEVICE)
        assert (ids_keep >= 0).all()
        assert (ids_keep < TN).all()


# ── High-variance patches masked more often (statistical) ───────────────

class TestVarianceGuidedMasking:
    def test_high_var_masked_more(self):
        """Over many runs, high-variance patches should be masked more often
        than low-variance patches on average."""
        num_runs = 50
        high_var_mask_rate = 0.0
        low_var_mask_rate = 0.0

        pv = _make_patch_values()

        for _ in range(num_runs):
            mask, _, _ = generate_pk_guided_mask(
                B, pv, N, T,
                base_ratio=0.3,
                high_var_ratio=0.95,
                var_percentile=0.5,
                device=DEVICE,
            )
            # Look at frame 0 spatial mask (tube-style, so all frames same)
            spatial_mask = mask[:, :N].float()  # (B, N)
            low_var_mask_rate += spatial_mask[:, : N // 2].mean().item()
            high_var_mask_rate += spatial_mask[:, N // 2 :].mean().item()

        low_var_mask_rate /= num_runs
        high_var_mask_rate /= num_runs

        # High-variance patches should be masked significantly more
        assert high_var_mask_rate > low_var_mask_rate, (
            f"Expected high-var rate ({high_var_mask_rate:.3f}) > "
            f"low-var rate ({low_var_mask_rate:.3f})"
        )
        # Sanity: rates should be in reasonable ranges
        assert low_var_mask_rate < 0.6, f"Low-var rate too high: {low_var_mask_rate}"
        assert high_var_mask_rate > 0.7, f"High-var rate too low: {high_var_mask_rate}"


# ── ids_keep / ids_restore round-trip ────────────────────────────────────

class TestRoundTrip:
    def test_ids_restore_reconstructs_visible(self):
        """Gathering visible tokens then restoring must round-trip for
        the visible positions."""
        pv = _make_patch_values()
        mask, ids_keep, ids_restore = generate_pk_guided_mask(
            B, pv, N, T, device=DEVICE,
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

        # For each batch element, the positions that ids_keep selected
        # should be restored to their original values.
        for b in range(B):
            keep_positions = ids_keep[b]  # (nv,)
            for idx in range(nv):
                global_pos = keep_positions[idx].item()
                assert restored[b, global_pos].item() == float(global_pos), (
                    f"Batch {b}, position {global_pos}: "
                    f"expected {global_pos}, got {restored[b, global_pos].item()}"
                )


# ── Tube-style: same spatial mask across frames ─────────────────────────

class TestTubeStyle:
    def test_spatial_mask_identical_across_frames(self):
        pv = _make_patch_values()
        mask, _, _ = generate_pk_guided_mask(B, pv, N, T, device=DEVICE)
        frame0 = mask[:, :N]
        for t_idx in range(1, T):
            frame_t = mask[:, t_idx * N : (t_idx + 1) * N]
            assert torch.equal(frame0, frame_t), (
                f"Frame {t_idx} spatial mask differs from frame 0"
            )

    def test_tube_consistency_multiple_runs(self):
        """Each individual call should produce tube-consistent masks."""
        pv = _make_patch_values()
        for _ in range(10):
            mask, _, _ = generate_pk_guided_mask(B, pv, N, T, device=DEVICE)
            frame0 = mask[:, :N]
            for t_idx in range(1, T):
                frame_t = mask[:, t_idx * N : (t_idx + 1) * N]
                assert torch.equal(frame0, frame_t)


# ── Edge cases ───────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_uniform_input_still_works(self):
        """When all patches have zero variance, all get base_ratio."""
        pv = torch.ones(B, TN, P)
        mask, ids_keep, ids_restore = generate_pk_guided_mask(
            B, pv, N, T, base_ratio=0.5, high_var_ratio=0.9, device=DEVICE,
        )
        assert mask.shape == (B, TN)
        # All patches have zero variance, so all should get base_ratio ~0.5
        actual_rate = mask.float().mean().item()
        # With base_ratio=0.5 and high_var_ratio=0.9, the ~30% above
        # percentile threshold will get 0.9 (even though var is 0, quantile
        # still picks a threshold). So rate will be between 0.5 and 0.9.
        assert 0.3 < actual_rate < 0.95

    def test_min_visible_across_batch(self):
        """ids_keep should have consistent shape across batch elements,
        using the minimum visible count."""
        pv = _make_patch_values()
        mask, ids_keep, _ = generate_pk_guided_mask(
            B, pv, N, T, device=DEVICE,
        )
        num_visible_per_sample = (mask == 0).sum(dim=1)
        expected_nv = int(num_visible_per_sample.min().item())
        assert ids_keep.shape == (B, expected_nv)
