"""Evaluation script with bootstrap confidence intervals."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
import pytorch_lightning as pl
from sklearn.metrics import roc_auc_score, accuracy_score

from pk_mae.data.datamodule import BreastDCEDataModule


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute metric with bootstrap 95% CI."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        scores.append(metric_fn(yt, yp))
    scores = np.array(scores)
    alpha = (1 - ci) / 2
    lo = np.percentile(scores, 100 * alpha)
    hi = np.percentile(scores, 100 * (1 - alpha))
    return float(np.mean(scores)), float(lo), float(hi)


def sensitivity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0


def specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = cfg["training"].get("seed", 42)
    pl.seed_everything(seed, workers=True)

    d = cfg["data"]
    ts = d["target_size"]

    dm = BreastDCEDataModule(
        csv_path=d["csv_path"],
        data_root=d["data_root"],
        batch_size=d.get("batch_size", 4),
        num_workers=d.get("num_workers", 4),
        target_d=ts[0], target_h=ts[1], target_w=ts[2],
        padding_mm=d["padding_mm"],
        split="train",
        transform=None,
    )
    dm.setup(stage="test")

    # Load model
    model_cls_name = args.model_class
    if model_cls_name == "PCRClassifier":
        from pk_mae.models.classifier import PCRClassifier
        model = PCRClassifier.load_from_checkpoint(args.checkpoint)
    elif model_cls_name == "Baseline3DCNN":
        from pk_mae.models.baseline_3d import Baseline3DCNN
        model = Baseline3DCNN.load_from_checkpoint(args.checkpoint)
    else:
        raise ValueError(f"Unknown model class: {model_cls_name}")

    model.eval()
    model.freeze()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Collect predictions
    all_probs, all_labels = [], []
    for batch in dm.test_dataloader():
        x = batch["volume"].to(device)
        y = batch["label"]
        with torch.no_grad():
            logits = model(x)
        probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy())

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)
    y_pred = (y_prob >= 0.5).astype(int)

    # Metrics with bootstrap CI
    n_boot = args.n_bootstrap

    auc_mean, auc_lo, auc_hi = bootstrap_ci(
        y_true, y_prob, roc_auc_score, n_boot=n_boot,
    )
    acc_mean, acc_lo, acc_hi = bootstrap_ci(
        y_true, y_pred, accuracy_score, n_boot=n_boot,
    )
    sens_mean, sens_lo, sens_hi = bootstrap_ci(
        y_true, y_pred, sensitivity, n_boot=n_boot,
    )
    spec_mean, spec_lo, spec_hi = bootstrap_ci(
        y_true, y_pred, specificity, n_boot=n_boot,
    )

    print(f"\n{'Metric':<15} {'Value':>8} {'95% CI':>20}")
    print("-" * 45)
    print(f"{'AUC':<15} {auc_mean:>8.4f} [{auc_lo:.4f}, {auc_hi:.4f}]")
    print(f"{'Accuracy':<15} {acc_mean:>8.4f} [{acc_lo:.4f}, {acc_hi:.4f}]")
    print(f"{'Sensitivity':<15} {sens_mean:>8.4f} [{sens_lo:.4f}, {sens_hi:.4f}]")
    print(f"{'Specificity':<15} {spec_mean:>8.4f} [{spec_lo:.4f}, {spec_hi:.4f}]")
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument(
        "--config", type=str, default="pk_mae/configs/finetune.yaml",
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--model_class", type=str, default="PCRClassifier",
        choices=["PCRClassifier", "Baseline3DCNN"],
    )
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    return parser.parse_args()


if __name__ == "__main__":
    main()
