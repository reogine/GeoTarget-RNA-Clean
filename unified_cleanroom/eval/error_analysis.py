"""Stage 1 error analysis: Bartel seed-stratum breakdown and Klimentova seen-miRNA breakdown."""
from __future__ import annotations

import numpy as np
import pandas as pd

from unified_cleanroom.data.splits import canonicalize_mirna_id
from unified_cleanroom.eval.metrics import evaluate_stage1_metrics

SEED_ORDER = ["1_8mer", "2_7mer_m8", "3_7mer_A1", "4_6mer", "5_Non_Canonical"]


def compute_stage1_error_analysis(
    pred_df: pd.DataFrame,
    model_names: list[str],
    train_mirnas: list[str],
) -> dict:
    """Compute seed-stratum metrics and Klimentova seen-vs-unseen miRNA breakdown."""
    train_mir_set = {canonicalize_mirna_id(m) for m in train_mirnas if canonicalize_mirna_id(m)}

    seed_strata: dict[str, dict] = {}
    for ds_name in pred_df["dataset"].unique().tolist():
        ds_sub = pred_df[pred_df["dataset"] == ds_name]
        ds_strata: dict[str, dict] = {}
        for st in SEED_ORDER:
            sub = ds_sub[ds_sub["seed_type"] == st]
            if len(sub) == 0:
                continue
            y_sub = sub["label"].to_numpy(dtype=int)
            stratum_entry: dict[str, object] = {
                "n_samples": int(len(sub)),
                "n_pos": int(y_sub.sum()),
                "prevalence": float(y_sub.mean()),
                "models": {},
            }
            if len(np.unique(y_sub)) >= 2:
                for m_name in model_names:
                    p_col = f"prob_{m_name}"
                    rp_col = f"raw_prob_{m_name}"
                    rp = sub[rp_col].to_numpy(dtype=float) if rp_col in sub.columns else None
                    stratum_entry["models"][m_name] = evaluate_stage1_metrics(
                        y_sub, sub[p_col].to_numpy(dtype=float), raw_prob=rp
                    )
            ds_strata[st] = stratum_entry
        seed_strata[ds_name] = ds_strata

    # Klimentova seen-miRNA breakdown
    klim_df = pred_df[pred_df["dataset"] == "Klimentova2022_test"].copy()
    klim_mir_canon = klim_df["miRNA"].map(canonicalize_mirna_id)
    seen_mask = klim_mir_canon.isin(train_mir_set).to_numpy(dtype=bool)
    unseen_mask = ~seen_mask

    klimentova_seen_mirna_breakdown: dict[str, object] = {
        "n_total": int(len(klim_df)),
        "n_seen_mirna_rows": int(seen_mask.sum()),
        "seen_mirna_fraction": float(seen_mask.mean()) if len(klim_df) > 0 else 0.0,
        "n_unseen_mirna_rows": int(unseen_mask.sum()),
        "seen_mirna_subset": {},
        "unseen_mirna_subset": {},
    }

    for subset_key, mask in (
        ("seen_mirna_subset", seen_mask),
        ("unseen_mirna_subset", unseen_mask),
    ):
        sub = klim_df[mask]
        y_sub = sub["label"].to_numpy(dtype=int)
        block: dict[str, object] = {
            "n_samples": int(len(sub)),
            "n_pos": int(y_sub.sum()) if len(sub) > 0 else 0,
            "n_unique_mirnas": int(sub["miRNA"].nunique()) if len(sub) > 0 else 0,
            "models": {},
        }
        if len(sub) > 0 and len(np.unique(y_sub)) >= 2:
            for m_name in model_names:
                p_col = f"prob_{m_name}"
                rp_col = f"raw_prob_{m_name}"
                rp = sub[rp_col].to_numpy(dtype=float) if rp_col in sub.columns else None
                block["models"][m_name] = evaluate_stage1_metrics(
                    y_sub, sub[p_col].to_numpy(dtype=float), raw_prob=rp
                )
        klimentova_seen_mirna_breakdown[subset_key] = block

    return {
        "seed_strata": seed_strata,
        "klimentova_seen_mirna_breakdown": klimentova_seen_mirna_breakdown,
    }
