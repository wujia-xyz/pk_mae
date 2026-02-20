"""Unit tests for PCRClassifier and FocalLoss."""

import pytest
import torch
import pytorch_lightning as pl

from pk_mae.models.classifier import PCRClassifier, FocalLoss


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def model():
    """Create a small PCRClassifier for testing (shallow encoder)."""
    return PCRClassifier(
        img_size=(32, 96, 96),
        in_chans=1,
        num_frames=3,
        tubelet_size=(8, 8, 8),
        embed_dim=384,
        encoder_depth=2,       # shallow for speed
        encoder_num_heads=6,
        pretrained_ckpt=None,
        freeze_epochs=5,
        encoder_lr_scale=0.1,
        dropout=0.3,
        lr=5e-5,
    )


@pytest.fixture
def dummy_input():
    """(B=2, T=3, C=1, D=32, H=96, W=96)"""
    return torch.randn(2, 3, 1, 32, 96, 96)


@pytest.fixture
def focal_loss():
    return FocalLoss(alpha=0.7, gamma=2.0)


# ---------------------------------------------------------------------------
# Forward pass shape tests
# ---------------------------------------------------------------------------

class TestForwardShape:
    def test_forward_output_shape(self, model, dummy_input):
        """Input (B, 3, 1, 32, 96, 96) → output (B, 1)."""
        logits = model(dummy_input)
        assert logits.shape == (2, 1)

    def test_forward_output_dtype(self, model, dummy_input):
        """Output should be float."""
        logits = model(dummy_input)
        assert logits.dtype == torch.float32


# ---------------------------------------------------------------------------
# FocalLoss tests
# ---------------------------------------------------------------------------

class TestFocalLoss:
    def test_returns_scalar(self, focal_loss):
        """FocalLoss should return a scalar tensor."""
        logits = torch.randn(4, 1)
        targets = torch.tensor([0, 1, 1, 0], dtype=torch.float32)
        loss = focal_loss(logits, targets)
        assert loss.dim() == 0

    def test_is_differentiable(self, focal_loss):
        """FocalLoss should be differentiable."""
        logits = torch.randn(4, 1, requires_grad=True)
        targets = torch.tensor([0, 1, 1, 0], dtype=torch.float32)
        loss = focal_loss(logits, targets)
        loss.backward()
        assert logits.grad is not None

    def test_positive_misclassified_higher_loss(self):
        """With alpha=0.7, misclassified positives should get higher loss
        than misclassified negatives (same confidence level)."""
        fl = FocalLoss(alpha=0.7, gamma=2.0)

        # Misclassified positive: true=1, predicted strongly negative
        logits_pos = torch.tensor([-3.0]).unsqueeze(-1)
        target_pos = torch.tensor([1.0])
        loss_pos = fl(logits_pos, target_pos)

        # Misclassified negative: true=0, predicted strongly positive
        logits_neg = torch.tensor([3.0]).unsqueeze(-1)
        target_neg = torch.tensor([0.0])
        loss_neg = fl(logits_neg, target_neg)

        # Positive misclassification should have higher loss (alpha=0.7 > 0.3)
        assert loss_pos.item() > loss_neg.item()

    def test_easy_samples_lower_loss(self):
        """Gamma > 0 should reduce loss for easy (well-classified) samples
        compared to gamma=0."""
        fl_focal = FocalLoss(alpha=0.5, gamma=2.0)
        fl_plain = FocalLoss(alpha=0.5, gamma=0.0)

        # Easy sample: true=1, predicted strongly positive
        logits = torch.tensor([5.0]).unsqueeze(-1)
        targets = torch.tensor([1.0])

        loss_focal = fl_focal(logits, targets)
        loss_plain = fl_plain(logits, targets)

        assert loss_focal.item() < loss_plain.item()


# ---------------------------------------------------------------------------
# Encoder freeze / unfreeze tests
# ---------------------------------------------------------------------------

class TestFreezeUnfreeze:
    def test_freeze_encoder(self, model):
        """After freeze, all encoder params should have requires_grad=False."""
        model.freeze_encoder()
        for p in model.encoder.parameters():
            assert p.requires_grad is False

    def test_unfreeze_encoder(self, model):
        """After unfreeze, all encoder params should have requires_grad=True."""
        model.freeze_encoder()
        model.unfreeze_encoder()
        for p in model.encoder.parameters():
            assert p.requires_grad is True

    def test_head_always_trainable(self, model):
        """Head params should remain trainable even when encoder is frozen."""
        model.freeze_encoder()
        for p in model.head.parameters():
            assert p.requires_grad is True

    def test_on_train_epoch_start_freezes(self, model):
        """Encoder should be frozen during warmup epochs."""
        model._current_fx_name = "on_train_epoch_start"
        # Simulate epoch 0 (< freeze_epochs=5)
        model.trainer = None  # will use current_epoch property
        # Manually set current_epoch via trainer mock
        class FakeTrainer:
            current_epoch = 0
        model._trainer = FakeTrainer()
        model.on_train_epoch_start()
        for p in model.encoder.parameters():
            assert p.requires_grad is False

    def test_on_train_epoch_start_unfreezes(self, model):
        """Encoder should be unfrozen after warmup epochs."""
        class FakeTrainer:
            current_epoch = 5
        model._trainer = FakeTrainer()
        model.on_train_epoch_start()
        for p in model.encoder.parameters():
            assert p.requires_grad is True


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

    def test_encoder_lr_scale_applied(self, model):
        """Encoder param group should have lr = base_lr * encoder_lr_scale."""
        result = model.configure_optimizers()
        opt = result["optimizer"]

        # param_groups[0] = encoder, param_groups[1] = head
        encoder_lr = opt.param_groups[0]["lr"]
        head_lr = opt.param_groups[1]["lr"]

        assert encoder_lr == pytest.approx(model.lr * model.encoder_lr_scale)
        assert head_lr == pytest.approx(model.lr)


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
