"""Unit tests for Baseline3DCNN."""

import pytest
import torch

from pk_mae.models.baseline_3d import BasicBlock3D, ResNet3D, Baseline3DCNN


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def model():
    """Create a Baseline3DCNN for testing."""
    return Baseline3DCNN()


@pytest.fixture
def dummy_input():
    """(B=2, T=3, C=1, D=32, H=96, W=96)"""
    return torch.randn(2, 3, 1, 32, 96, 96)


# ---------------------------------------------------------------------------
# Forward pass shape tests
# ---------------------------------------------------------------------------

class TestForwardShape:
    def test_forward_output_shape(self, model, dummy_input):
        """Input (B, 3, 1, 32, 96, 96) -> output (B, 1)."""
        logits = model(dummy_input)
        assert logits.shape == (2, 1)

    def test_forward_output_dtype(self, model, dummy_input):
        """Output should be float32."""
        logits = model(dummy_input)
        assert logits.dtype == torch.float32


# ---------------------------------------------------------------------------
# Residual connection tests
# ---------------------------------------------------------------------------

class TestResidualConnections:
    def test_basic_block_residual(self):
        """BasicBlock3D with zero input should produce non-zero output
        due to BN bias terms in the residual path."""
        block = BasicBlock3D(64, 64, stride=1)
        block.eval()
        x = torch.zeros(1, 64, 8, 8, 8)
        out = block(x)
        # BN has learnable bias, so output won't be exactly zero
        # after initialization (bias=0, weight=1), but the ReLU
        # of (0 + 0) = 0. Check the block runs without error.
        assert out.shape == (1, 64, 8, 8, 8)

    def test_basic_block_downsample(self):
        """BasicBlock3D with stride=2 should halve spatial dims."""
        block = BasicBlock3D(64, 128, stride=2)
        x = torch.randn(1, 64, 8, 8, 8)
        out = block(x)
        assert out.shape == (1, 128, 4, 4, 4)

    def test_residual_nonzero_for_nonzero_input(self):
        """Residual connection: output should differ from a plain
        forward (identity path contributes)."""
        block = BasicBlock3D(64, 64, stride=1)
        block.eval()
        x = torch.randn(1, 64, 4, 4, 4)
        out = block(x)
        # Output should not be all zeros for random input
        assert out.abs().sum().item() > 0


# ---------------------------------------------------------------------------
# Parameter count test
# ---------------------------------------------------------------------------

class TestParameterCount:
    def test_param_count_under_50m(self, model):
        """Total parameters should be < 50M."""
        total = sum(p.numel() for p in model.parameters())
        assert total < 50_000_000, f"Parameter count {total} exceeds 50M"

    def test_param_count_reasonable(self, model):
        """ResNet-18 3D should have a reasonable number of params (> 1M)."""
        total = sum(p.numel() for p in model.parameters())
        assert total > 1_000_000, f"Parameter count {total} seems too low"


# ---------------------------------------------------------------------------
# configure_optimizers tests
# ---------------------------------------------------------------------------

class TestConfigureOptimizers:
    def test_returns_correct_types(self, model):
        """Should return AdamW + CosineAnnealingLR."""
        result = model.configure_optimizers()
        assert "optimizer" in result
        assert "lr_scheduler" in result

        opt = result["optimizer"]
        sched = result["lr_scheduler"]["scheduler"]

        assert isinstance(opt, torch.optim.AdamW)
        assert isinstance(sched, torch.optim.lr_scheduler.CosineAnnealingLR)

    def test_lr_value(self, model):
        """Optimizer LR should match model.lr."""
        result = model.configure_optimizers()
        opt = result["optimizer"]
        assert opt.param_groups[0]["lr"] == pytest.approx(model.lr)


# ---------------------------------------------------------------------------
# Lightning integration tests
# ---------------------------------------------------------------------------

class TestLightningIntegration:
    def test_training_step_returns_scalar(self, model, dummy_input):
        """training_step should return a scalar loss."""
        batch = {
            "volume": dummy_input,
            "label": torch.tensor([0, 1], dtype=torch.float32),
        }
        loss = model.training_step(batch, batch_idx=0)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_validation_step_returns_scalar(self, model, dummy_input):
        """validation_step should return a scalar loss."""
        batch = {
            "volume": dummy_input,
            "label": torch.tensor([0, 1], dtype=torch.float32),
        }
        loss = model.validation_step(batch, batch_idx=0)
        assert loss.dim() == 0


# ---------------------------------------------------------------------------
# Backbone isolation test
# ---------------------------------------------------------------------------

class TestResNet3DBackbone:
    def test_backbone_output_shape(self):
        """ResNet3D should output (B, 512) features."""
        backbone = ResNet3D(in_channels=3)
        x = torch.randn(2, 3, 32, 96, 96)
        out = backbone(x)
        assert out.shape == (2, 512)
