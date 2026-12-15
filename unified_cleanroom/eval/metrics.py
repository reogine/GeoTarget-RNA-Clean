"""Stage 1 evaluation metrics, 10-bin ECE, and dynamic Bayes prior shift."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute uniform-bin Expected Calibration Error (10 bins)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_p >= bins[i]) & (y_p <= bins[i + 1])
        else:
            mask = (y_p >= bins[i]) & (y_p < bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y_t[mask])) - float(np.mean(y_p[mask])))
    return float(ece)


def apply_bayes_shift(y_prob: np.ndarray, log_shift: float) -> np.ndarray:
    """Apply analytical Bayes prior-shift adjustment in logit space."""
    p_clipped = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clipped / (1.0 - p_clipped))
    return 1.0 / (1.0 + np.exp(-(logits - float(log_shift))))


def evaluate_stage1_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    raw_prob: np.ndarray | None = None,
) -> dict:
    """Compute exact Stage 1 classification and calibration metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    rp_arr = p_arr if raw_prob is None else np.asarray(raw_prob, dtype=np.float64)

    return {
        "aps": float(average_precision_score(y_arr, p_arr)),
        "auroc": float(roc_auc_score(y_arr, p_arr)),
        "brier": float(brier_score_loss(y_arr, p_arr)),
        "ece": float(compute_ece(y_arr, p_arr, n_bins=10)),
        "mcc": float(matthews_corrcoef(y_arr, (p_arr >= 0.5).astype(int))),
        "raw_brier": float(brier_score_loss(y_arr, rp_arr)),
        "raw_ece": float(compute_ece(y_arr, rp_arr, n_bins=10)),
        "n_samples": int(len(y_arr)),
    }
