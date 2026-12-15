"""Clustered bootstrap (B >= 2000), TOST equivalence, and Holm-Bonferroni correction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    """Apply step-down Holm-Bonferroni family-wise error rate correction."""
    items = sorted(p_dict.items(), key=lambda x: x[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    cum_max = 0.0
    for rank, (k, p_val) in enumerate(items):
        adj_p = min(1.0, float(p_val) * (m - rank))
        cum_max = max(cum_max, adj_p)
        adjusted[k] = min(1.0, cum_max)
    return adjusted


def clustered_bootstrap_comparison(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    cluster_series: pd.Series,
    n_bootstrap: int = 2000,
    seed: int = 42,
    tost_margin: float = 0.01,
) -> dict:
    """Perform paired clustered bootstrap resampling over discrete cluster IDs."""
    rng = np.random.default_rng(seed)
    unique_clusters = cluster_series.unique()
    n_clusters = len(unique_clusters)
    cluster_to_idx = cluster_series.groupby(cluster_series).indices

    y_arr = np.asarray(y_true, dtype=int)
    pa_arr = np.asarray(p_a, dtype=np.float64)
    pb_arr = np.asarray(p_b, dtype=np.float64)

    pt_aps_a = float(average_precision_score(y_arr, pa_arr))
    pt_aps_b = float(average_precision_score(y_arr, pb_arr))
    pt_delta_aps = float(pt_aps_a - pt_aps_b)

    pt_auc_a = float(roc_auc_score(y_arr, pa_arr))
    pt_auc_b = float(roc_auc_score(y_arr, pb_arr))
    pt_delta_auc = float(pt_auc_a - pt_auc_b)

    pt_brier_a = float(brier_score_loss(y_arr, pa_arr))
    pt_brier_b = float(brier_score_loss(y_arr, pb_arr))
    pt_delta_brier = float(pt_brier_a - pt_brier_b)

    d_aps = np.zeros(n_bootstrap, dtype=np.float64)
    d_auc = np.zeros(n_bootstrap, dtype=np.float64)
    d_brier = np.zeros(n_bootstrap, dtype=np.float64)
    valid_reps = 0

    for b in range(n_bootstrap):
        sampled_clusters = rng.choice(unique_clusters, size=n_clusters, replace=True)
        sample_indices = np.concatenate([cluster_to_idx[c] for c in sampled_clusters])

        y_s = y_arr[sample_indices]
        pa_s = pa_arr[sample_indices]
        pb_s = pb_arr[sample_indices]

        if len(np.unique(y_s)) < 2:
            continue

        d_aps[valid_reps] = average_precision_score(y_s, pa_s) - average_precision_score(y_s, pb_s)
        d_auc[valid_reps] = roc_auc_score(y_s, pa_s) - roc_auc_score(y_s, pb_s)
        d_brier[valid_reps] = brier_score_loss(y_s, pa_s) - brier_score_loss(y_s, pb_s)
        valid_reps += 1

    d_aps = d_aps[:valid_reps]
    d_auc = d_auc[:valid_reps]
    d_brier = d_brier[:valid_reps]

    ci95_aps = [float(np.percentile(d_aps, 2.5)), float(np.percentile(d_aps, 97.5))]
    ci90_aps = [float(np.percentile(d_aps, 5.0)), float(np.percentile(d_aps, 95.0))]
    ci95_auc = [float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))]
    ci95_brier = [float(np.percentile(d_brier, 2.5)), float(np.percentile(d_brier, 97.5))]

    p_raw_aps = float((2 * min(np.sum(d_aps <= 0), np.sum(d_aps >= 0)) + 1) / (valid_reps + 1))
    p_raw_auc = float((2 * min(np.sum(d_auc <= 0), np.sum(d_auc >= 0)) + 1) / (valid_reps + 1))
    p_raw_brier = float((2 * min(np.sum(d_brier <= 0), np.sum(d_brier >= 0)) + 1) / (valid_reps + 1))

    p_tost_lower = float((np.sum(d_aps <= -tost_margin) + 1) / (valid_reps + 1))
    p_tost_upper = float((np.sum(d_aps >= +tost_margin) + 1) / (valid_reps + 1))
    p_tost = max(p_tost_lower, p_tost_upper)

    return {
        "n_bootstrap": int(valid_reps),
        "n_clusters": int(n_clusters),
        "tost_margin": float(tost_margin),
        "delta_aps_point_estimate": pt_delta_aps,
        "delta_aps_mean": float(np.mean(d_aps)),
        "delta_aps_ci95": ci95_aps,
        "delta_aps_ci90_tost": ci90_aps,
        "p_raw_aps": p_raw_aps,
        "p_tost_equiv_aps": p_tost,
        "delta_auroc_point_estimate": pt_delta_auc,
        "delta_auroc_mean": float(np.mean(d_auc)),
        "delta_auroc_ci95": ci95_auc,
        "p_raw_auroc": p_raw_auc,
        "delta_brier_point_estimate": pt_delta_brier,
        "delta_brier_mean": float(np.mean(d_brier)),
        "delta_brier_ci95": ci95_brier,
        "p_raw_brier": p_raw_brier,
    }
