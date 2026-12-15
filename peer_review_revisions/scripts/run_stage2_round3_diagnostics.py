#!/usr/bin/env python3
"""Round-3 Stage-2 & Statistical Diagnostics Suite (runs on 1 A100 GPU in ~3 min):
1. Webb 6-point restricted wild cluster bootstrap (MacKinnon, Nielsen & Webb 2021/2023):
   Bootstraps the studentized two-way CGM V_3 t-statistic (recomputing CGM SE per draw)
   on per-pair loss and empirical influence-function differences under the restricted null H_0
   (NO mean subtraction before scaling) with Webb 6-point weights clustered along the miRNA axis
   (B = 9,999), for HeLa (G = 7: Full, UTR-Disjoint, TS-Aligned) and GSE140218 HEK293FT
   (G = 12 and G = 10 seed-disjoint) across Pearson r, Spearman rho, and R^2.
2. 4-column Zero-Test-Seed OLS calibration table (mean(yhat), SD(yhat), alpha, beta, R^2 retention)
   confirming the 24.1% SD shrinkage mechanism.
3. 3-seed Stage-2 ablations for Table 9A:
   - No_10D_Aux (256D Stage-1 duplex embeddings + 4D global UTR features; 10D local aux removed)
   - Random_Stage1_Weights (full Stage-2 architecture over randomly initialized Stage-1 weights)
4. Actual wall-clock Stage-2 full-UTR latency on representative 1 kb / 2 kb / 3 kb UTRs
   vs official miRBind2-3UTR V4, splitting amortizable target RNAfold, pair-specific concat RNAfold,
   non-amortizable 6D RNAduplexfold, and neural forward pass (CPU 1-thread & A100 GPU).
5. Exact Klimentova2022_test Bayes ECE (raw vs Bayes-shifted) for v26 & MB Stage-1 models.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import RNA
from scipy import stats
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.config import STAGE1_CKPT_DIR, STAGE1_DATA_DIR, STAGE1_DIR, STAGE2_CKPT_DIR
from unified_cleanroom.data.features import extract_canonical_physics_6d, normalize_rna
from unified_cleanroom.data.stage2_dataset import (
    CSRUTRDataset,
    extract_utr_windows,
    load_dynamic_bayes_shift,
    make_csr_collate_fn,
    unpack_stem_bits,
)
from unified_cleanroom.eval.metrics import apply_bayes_shift, evaluate_stage1_metrics
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, NoGraphModel
from unified_cleanroom.models.geotarget_stage2 import GeoTarget3UTRRepressionNet, load_mirbind2_v4_model
from unified_cleanroom.train.trainer_stage1 import eval_flat_model, set_seed

REV_DIR = ROOT / "peer_review_revisions"
OUT_DIR = REV_DIR / "outputs"
ART_DIR = ROOT / "unified_cleanroom" / "data" / "artifacts"
MB_DIR = ROOT / "mirbench_scale_experiment"

WEBB6_WEIGHTS = np.array(
    [-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# 1. Exact Empirical Influence Functions & Webb 6-Point Restricted WCB (V_3)
# ---------------------------------------------------------------------------

def _if_pearson_r(y: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray]:
    yc = y - y.mean()
    xc = x - x.mean()
    sy = math.sqrt(float(np.mean(yc * yc)))
    sx = math.sqrt(float(np.mean(xc * xc)))
    if sy < 1e-12 or sx < 1e-12:
        return 0.0, np.zeros_like(y, dtype=np.float64)
    yt = yc / sy
    xt = xc / sx
    r = float(np.mean(yt * xt))
    # Empirical IF has exact mean 0
    inf = yt * xt - 0.5 * r * (yt * yt + xt * xt)
    return r, inf


def _pseudo_obs_for_contrast(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict[str, tuple[float, np.ndarray]]:
    y = np.asarray(y, dtype=np.float64)
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)

    # Pearson r
    ra, if_ra = _if_pearson_r(y, p_a)
    rb, if_rb = _if_pearson_r(y, p_b)
    dr = ra - rb
    z_r = dr + (if_ra - if_rb)

    # Spearman rho (Pearson r on midranks)
    ry = stats.rankdata(y).astype(np.float64)
    rpa = stats.rankdata(p_a).astype(np.float64)
    rpb = stats.rankdata(p_b).astype(np.float64)
    sa, if_sa = _if_pearson_r(ry, rpa)
    sb, if_sb = _if_pearson_r(ry, rpb)
    ds = sa - sb
    z_s = ds + (if_sa - if_sb)

    # R^2 (exact delta-method IF + raw scaled MSE loss contrast)
    var_y = float(np.mean((y - y.mean()) ** 2))
    ea2 = (y - p_a) ** 2
    eb2 = (y - p_b) ** 2
    dr2 = float((eb2.mean() - ea2.mean()) / var_y)
    # Exact IF for R^2_A - R^2_B = (MSE_B - MSE_A) / Var(y)
    z_r2 = (eb2 - ea2) / var_y - dr2 * (((y - y.mean()) ** 2) / var_y - 1.0)
    # Also verify pure per-pair loss diff (scaled by 1/var_y)
    z_r2_loss = (eb2 - ea2) / var_y

    return {
        "delta_pearson_r": (dr, z_r),
        "delta_spearman_rho": (ds, z_s),
        "delta_r2": (dr2, z_r2),
        "delta_r2_pure_loss": (dr2, z_r2_loss),
    }


def webb6_restricted_wcb_cgm_v3(
    z: np.ndarray,
    mirna_ids: np.ndarray,
    gene_ids: np.ndarray,
    n_boot: int = 9999,
    seed: int = 42,
) -> dict:
    """Webb 6-point restricted wild cluster bootstrap (MacKinnon, Nielsen & Webb 2021/2023)
    for the studentized two-way CGM V_3 t-statistic on per-pair scores z_i.

    Under H_0: E[z_i] = 0 (restricted null, NO mean subtraction before scaling):
        z_i^* = w_{g(i)} * z_i,  w_g ~ Webb-6-point i.i.d. across G_1 miRNA clusters.
    For EVERY bootstrap draw b = 1..B, we recompute BOTH zbar^* and the two-way CGM
    variance estimator V_3(z^*) = V_mirna(z^*) + V_gene(z^*) - V_cell(z^*), then
    form t^* = zbar^* / sqrt(V_3(z^*)).
    """
    z = np.asarray(z, dtype=np.float64)
    n = len(z)
    _, g_idx = np.unique(mirna_ids, return_inverse=True)
    _, h_idx = np.unique(gene_ids, return_inverse=True)
    G1 = int(g_idx.max() + 1)
    G2 = int(h_idx.max() + 1)

    # Aggregate into dense G2 x G1 cell matrix for exact O(G2*G1*B) vectorized CGM V_3!
    # Also track cell counts N_mat [G2, G1] so multi-isoform cells are handled 100% exactly!
    Z_mat = np.zeros((G2, G1), dtype=np.float64)
    N_mat = np.zeros((G2, G1), dtype=np.float64)
    np.add.at(Z_mat, (h_idx, g_idx), z)
    np.add.at(N_mat, (h_idx, g_idx), 1.0)
    cell_mask = N_mat > 0
    G12 = int(cell_mask.sum())

    S_g = Z_mat.sum(axis=0)   # [G1]
    n_g = N_mat.sum(axis=0)   # [G1]
    m_h = N_mat.sum(axis=1)   # [G2]

    c1_scale = G1 / max(G1 - 1.0, 1.0)
    c2_scale = G2 / max(G2 - 1.0, 1.0)
    c12_scale = G12 / max(G12 - 1.0, 1.0)
    inv_n2 = 1.0 / (n * n)

    # Observed two-way CGM V_3
    zbar_obs = float(S_g.sum() / n)
    e1_obs = S_g - n_g * zbar_obs
    e2_obs = Z_mat.sum(axis=1) - m_h * zbar_obs
    e12_obs = Z_mat[cell_mask] - N_mat[cell_mask] * zbar_obs

    v1_obs = c1_scale * float(np.sum(e1_obs * e1_obs)) * inv_n2
    v2_obs = c2_scale * float(np.sum(e2_obs * e2_obs)) * inv_n2
    v12_obs = c12_scale * float(np.sum(e12_obs * e12_obs)) * inv_n2
    v_cgm_obs_raw = v1_obs + v2_obs - v12_obs
    v_cgm_obs = v_cgm_obs_raw if v_cgm_obs_raw > 1e-18 else max(v1_obs, v2_obs, 1e-18)
    se_cgm_obs = math.sqrt(v_cgm_obs)
    se_mirna_obs = math.sqrt(max(v1_obs, 1e-18))
    t_obs_cgm = zbar_obs / se_cgm_obs
    t_obs_mirna = zbar_obs / se_mirna_obs

    # Precompute cell-level quantities for fast chunked vectorized bootstrap (B = 9,999)
    cell_z = Z_mat[cell_mask]    # [G12]
    cell_n = N_mat[cell_mask]    # [G12]
    cell_g = np.where(cell_mask)[1]  # [G12] miRNA index of each active cell
    # For sum_{cells} (w_g * cell_z - cell_n * zbar^*)^2:
    # = sum_g w_g^2 * Q_cell_g - 2 * zbar^* * sum_g w_g * R_cell_g + (zbar^*)^2 * sum(cell_n^2)
    Q_cell_g = np.bincount(cell_g, weights=cell_z * cell_z, minlength=G1)
    R_cell_g = np.bincount(cell_g, weights=cell_z * cell_n, minlength=G1)
    N_cell_sq_sum = float(np.sum(cell_n * cell_n))

    rng = np.random.default_rng(seed)
    W_all = rng.choice(WEBB6_WEIGHTS, size=(G1, n_boot))  # [G1, B]

    # 1. Bootstrap means (restricted null: NO mean subtraction before scaling!)
    wS = W_all * S_g[:, None]          # [G1, B]
    zbar_b = wS.sum(axis=0) / n        # [B]

    # 2. V_1^* (miRNA cluster variance per draw)
    e1_b = wS - n_g[:, None] * zbar_b[None, :]
    v1_b = c1_scale * np.sum(e1_b * e1_b, axis=0) * inv_n2

    # 3. V_2^* (gene cluster variance per draw) via matrix multiply [G2, G1] @ [G1, B]
    # Chunk B to keep memory tiny
    v2_b = np.empty(n_boot, dtype=np.float64)
    chunk = 2000
    for b0 in range(0, n_boot, chunk):
        b1 = min(n_boot, b0 + chunk)
        zh_b = Z_mat @ W_all[:, b0:b1]                 # [G2, chunk]
        e2_b = zh_b - m_h[:, None] * zbar_b[None, b0:b1]
        v2_b[b0:b1] = c2_scale * np.sum(e2_b * e2_b, axis=0) * inv_n2

    # 4. V_12^* (cell interaction variance per draw) — exact algebra!
    sum_e12_sq_b = (
        (W_all * W_all).T @ Q_cell_g
        - 2.0 * zbar_b * (W_all.T @ R_cell_g)
        + (zbar_b * zbar_b) * N_cell_sq_sum
    )
    v12_b = c12_scale * sum_e12_sq_b * inv_n2

    v_cgm_b_raw = v1_b + v2_b - v12_b
    nonpos_mask = v_cgm_b_raw <= 1e-18
    v_cgm_b = np.where(nonpos_mask, np.maximum(np.maximum(v1_b, v2_b), 1e-18), v_cgm_b_raw)
    se_cgm_b = np.sqrt(v_cgm_b)
    t_b_cgm = zbar_b / se_cgm_b

    # Also compute 1-way miRNA studentized WCR t-stat as a secondary diagnostic
    se_mirna_b = np.sqrt(np.maximum(v1_b, 1e-18))
    t_b_mirna = zbar_b / se_mirna_b

    p_wcr_cgm = float((1 + np.sum(np.abs(t_b_cgm) >= abs(t_obs_cgm))) / (n_boot + 1))
    p_wcr_mirna = float((1 + np.sum(np.abs(t_b_mirna) >= abs(t_obs_mirna))) / (n_boot + 1))
    p_t_df = float(2.0 * stats.t.sf(abs(t_obs_cgm), df=max(G1 - 1, 1)))

    return {
        "estimate": zbar_obs,
        "g_mirna": G1,
        "g_gene": G2,
        "n_pairs": int(n),
        "n_cells": G12,
        "se_cgm_v3": se_cgm_obs,
        "se_mirna_1way": se_mirna_obs,
        "se_gene_1way": math.sqrt(max(v2_obs, 1e-18)),
        "t_obs_cgm_v3": t_obs_cgm,
        "t_obs_mirna_1way": t_obs_mirna,
        "p_webb6_wcr_cgm_v3": p_wcr_cgm,
        "p_webb6_wcr_mirna_1way": p_wcr_mirna,
        "p_cgm_t_df_g1_minus_1": p_t_df,
        "n_boot": int(n_boot),
        "n_nonpos_cgm_draws": int(nonpos_mask.sum()),
        "t_boot_q95_abs": float(np.quantile(np.abs(t_b_cgm), 0.95)),
        "t_boot_q99_abs": float(np.quantile(np.abs(t_b_cgm), 0.99)),
    }


def run_webb6_suite() -> dict:
    print("[Diag 1] Running Webb 6-point restricted WCB (B=9,999, studentized CGM V_3)...", flush=True)
    out: dict = {"HeLa_McGeary2019": {}, "HEK293FT_GSE140218": {}}

    # HeLa (G = 7)
    df_h = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
    y_h = df_h["log2fc"].to_numpy(dtype=np.float64)
    mir_h = df_h["miRNA"].to_numpy()
    gene_h = df_h["RefSeq_ID"].to_numpy()
    disj_h = df_h["is_utr_disjoint"].to_numpy(dtype=bool)
    ts_mask_h = np.isfinite(df_h["TargetScan_Weighted_ContextPP"].to_numpy(dtype=np.float64))

    hela_subsets = [
        ("full", np.ones(len(df_h), dtype=bool), [
            ("GeoTarget_3UTR_vs_miRBind2_V4", "GeoTarget_3UTR", "miRBind2_3UTR"),
        ]),
        ("strictly_utr_disjoint", disj_h, [
            ("GeoTarget_3UTR_vs_miRBind2_V4", "GeoTarget_3UTR", "miRBind2_3UTR"),
        ]),
        ("ts_aligned", ts_mask_h, [
            ("GeoTarget_3UTR_vs_miRBind2_V4", "GeoTarget_3UTR", "miRBind2_3UTR"),
            ("GeoTarget_3UTR_vs_TargetScan_WC", "GeoTarget_3UTR", "TargetScan_Weighted_ContextPP"),
        ]),
        ("ts_aligned_utr_disjoint", ts_mask_h & disj_h, [
            ("GeoTarget_3UTR_vs_miRBind2_V4", "GeoTarget_3UTR", "miRBind2_3UTR"),
            ("GeoTarget_3UTR_vs_TargetScan_WC", "GeoTarget_3UTR", "TargetScan_Weighted_ContextPP"),
        ]),
    ]
    for sub_name, mask, comps in hela_subsets:
        out["HeLa_McGeary2019"][sub_name] = {}
        for comp_name, col_a, col_b in comps:
            pa = df_h[col_a].to_numpy(dtype=np.float64)[mask]
            pb = df_h[col_b].to_numpy(dtype=np.float64)[mask]
            pseudo = _pseudo_obs_for_contrast(y_h[mask], pa, pb)
            res = {}
            for mkey, (_, z_vec) in pseudo.items():
                res[mkey] = webb6_restricted_wcb_cgm_v3(z_vec, mir_h[mask], gene_h[mask], n_boot=9999, seed=42)
            out["HeLa_McGeary2019"][sub_name][comp_name] = res
            print(
                f"  HeLa[{sub_name}] {comp_name}: "
                f"dr={res['delta_pearson_r']['estimate']:+.4f} (p_WCR={res['delta_pearson_r']['p_webb6_wcr_cgm_v3']:.4f}), "
                f"drho={res['delta_spearman_rho']['estimate']:+.4f} (p_WCR={res['delta_spearman_rho']['p_webb6_wcr_cgm_v3']:.4f}), "
                f"dR2={res['delta_r2']['estimate']:+.4f} (p_WCR={res['delta_r2']['p_webb6_wcr_cgm_v3']:.4f})",
                flush=True,
            )

    # HEK293FT GSE140218 (G = 12 & G = 10 seed-disjoint & 4-axis disjoint)
    df_k = pd.read_parquet(OUT_DIR / "hek293ft_gse140218_predictions.parquet")
    y_k = df_k["log2fc"].to_numpy(dtype=np.float64)
    mir_k = df_k["miRNA"].to_numpy()
    gene_k = df_k["ENST"].to_numpy()
    sd_k = df_k["is_seed_disjoint_agarwal"].to_numpy(dtype=bool)
    ax4_k = df_k["is_4axis_disjoint_agarwal"].to_numpy(dtype=bool)

    hek_subsets = [
        ("all_12_mirnas", np.ones(len(df_k), dtype=bool)),
        ("seed_disjoint_10_mirnas", sd_k),
        ("four_axis_disjoint_10_mirnas", ax4_k),
    ]
    for sub_name, mask in hek_subsets:
        pa = df_k["GeoTarget_3UTR"].to_numpy(dtype=np.float64)[mask]
        pb = df_k["miRBind2_3UTR_V4"].to_numpy(dtype=np.float64)[mask]
        pseudo = _pseudo_obs_for_contrast(y_k[mask], pa, pb)
        res = {}
        for mkey, (_, z_vec) in pseudo.items():
            res[mkey] = webb6_restricted_wcb_cgm_v3(z_vec, mir_k[mask], gene_k[mask], n_boot=9999, seed=42)
        out["HEK293FT_GSE140218"][sub_name] = {"GeoTarget_3UTR_vs_miRBind2_V4": res}
        print(
            f"  HEK[{sub_name}] GeoTarget vs miRBind2: "
            f"dr={res['delta_pearson_r']['estimate']:+.4f} (p_WCR={res['delta_pearson_r']['p_webb6_wcr_cgm_v3']:.4f}), "
            f"drho={res['delta_spearman_rho']['estimate']:+.4f} (p_WCR={res['delta_spearman_rho']['p_webb6_wcr_cgm_v3']:.4f}), "
            f"dR2={res['delta_r2']['estimate']:+.4f} (p_WCR={res['delta_r2']['p_webb6_wcr_cgm_v3']:.4f})",
            flush=True,
        )

    return out


# ---------------------------------------------------------------------------
# 2. 4-Column Zero-Test-Seed OLS Calibration Table
# ---------------------------------------------------------------------------

def run_zero_seed_ols_table() -> dict:
    print("[Diag 2] Computing 4-column Zero-Test-Seed OLS calibration table...", flush=True)
    df_h = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
    y_all = df_h["log2fc"].to_numpy(dtype=np.float64)
    disj = df_h["is_utr_disjoint"].to_numpy(dtype=bool)

    zs_dir = OUT_DIR / "zero_seed_checkpoints" / "s2_shards"
    p_s42 = np.load(zs_dir / "s2_pred_seed42.npy").astype(np.float64)
    p_s43 = np.load(zs_dir / "s2_pred_seed43.npy").astype(np.float64)
    p_s44 = np.load(zs_dir / "s2_pred_seed44.npy").astype(np.float64)
    p_zs_ens = (p_s42 + p_s43 + p_s44) / 3.0

    models = {
        "GeoTarget_3UTR_Std_3Seed": df_h["GeoTarget_3UTR"].to_numpy(dtype=np.float64),
        "GeoTarget_3UTR_ZeroTestSeed_3Seed": p_zs_ens,
        "GeoTarget_3UTR_ZeroTestSeed_Seed42": p_s42,
        "GeoTarget_3UTR_ZeroTestSeed_Seed43": p_s43,
        "GeoTarget_3UTR_ZeroTestSeed_Seed44": p_s44,
        "miRBind2_3UTR_V4": df_h["miRBind2_3UTR"].to_numpy(dtype=np.float64),
    }

    def _calib_stats(y: np.ndarray, yhat: np.ndarray, std_sd: float) -> dict:
        my = float(np.mean(y))
        sdy = float(np.std(y))
        mp = float(np.mean(yhat))
        sdp = float(np.std(yhat))
        r = float(pearsonr(y, yhat)[0])
        rho = float(spearmanr(y, yhat)[0])
        r2 = float(r2_score(y, yhat))
        rmse = math.sqrt(float(mean_squared_error(y, yhat)))
        # OLS regression y = alpha + beta * yhat
        beta = float(np.cov(y, yhat, ddof=0)[0, 1] / max(float(np.var(yhat, ddof=0)), 1e-18))
        alpha = float(my - beta * mp)
        return {
            "n": int(len(y)),
            "y_mean": my,
            "y_sd": sdy,
            "yhat_mean": mp,
            "yhat_sd": sdp,
            "sd_ratio_vs_std": float(sdp / std_sd) if std_sd > 1e-12 else 1.0,
            "sd_shrinkage_pct_vs_std": float(100.0 * (1.0 - sdp / std_sd)) if std_sd > 1e-12 else 0.0,
            "ols_alpha": alpha,
            "ols_beta": beta,
            "pearson_r": r,
            "spearman_rho": rho,
            "r2": r2,
            "r2_retention_pct": float(100.0 * r2 / (r * r)) if (r * r > 1e-8 and r2 > 0) else 0.0,
            "rmse": rmse,
        }

    out = {}
    for split_name, mask in (("full", np.ones(len(df_h), dtype=bool)), ("strictly_utr_disjoint", disj)):
        std_sd = float(np.std(models["GeoTarget_3UTR_Std_3Seed"][mask]))
        out[split_name] = {
            mname: _calib_stats(y_all[mask], pred[mask], std_sd)
            for mname, pred in models.items()
        }
        zs = out[split_name]["GeoTarget_3UTR_ZeroTestSeed_3Seed"]
        st = out[split_name]["GeoTarget_3UTR_Std_3Seed"]
        mb = out[split_name]["miRBind2_3UTR_V4"]
        print(
            f"  OLS[{split_name}]: "
            f"Std(sd={st['yhat_sd']:.4f}, beta={st['ols_beta']:.4f}, ret={st['r2_retention_pct']:.2f}%) | "
            f"ZeroSeed(sd={zs['yhat_sd']:.4f}, shrink={zs['sd_shrinkage_pct_vs_std']:.1f}%, beta={zs['ols_beta']:.4f}, ret={zs['r2_retention_pct']:.2f}%) | "
            f"miRBind2(sd={mb['yhat_sd']:.4f}, beta={mb['ols_beta']:.4f}, ret={mb['r2_retention_pct']:.2f}%)",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# 3. 3-Seed Stage-2 Ablations: No_10D_Aux & Random_Stage1_Weights
# ---------------------------------------------------------------------------

class No10DAuxGeoTarget3UTRNet(nn.Module):
    """Exact GeoTarget3UTRRepressionNet with the 10D local window aux channels omitted (in_dim=256)."""

    def __init__(self, hidden_dim: int = 192, num_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.emb_norm = nn.LayerNorm(256)
        self.in_proj = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.conv_ctx1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False)
        self.conv_norm1 = nn.LayerNorm(hidden_dim)
        self.conv_ctx2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, bias=False)
        self.conv_norm2 = nn.LayerNorm(hidden_dim)
        self.ctx_drop = nn.Dropout(dropout)

        self.attn_heads = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, num_heads),
        )
        self.head_mix = nn.Parameter(torch.ones(num_heads) / num_heads)
        self.attn_out_norm = nn.LayerNorm(hidden_dim)

        self.add_gate = nn.Linear(hidden_dim, 64)
        self.add_val = nn.Linear(hidden_dim, 64)
        self.add_norm = nn.LayerNorm(64)

        self.max_proj = nn.Linear(hidden_dim, 64)
        self.max_norm = nn.LayerNorm(64)

        fc_in = hidden_dim + 64 + 64 + 4
        self.head = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x_win: torch.Tensor, mask: torch.Tensor, g_feats: torch.Tensor) -> torch.Tensor:
        m_float = mask.unsqueeze(-1).float()
        x_normed = self.emb_norm(x_win[..., :256])
        h = self.in_proj(x_normed) * m_float
        c1 = F.silu(self.conv_norm1(self.conv_ctx1(h.transpose(1, 2)).transpose(1, 2))) * m_float
        c2 = F.silu(self.conv_norm2(self.conv_ctx2(c1.transpose(1, 2)).transpose(1, 2))) * m_float
        h = (h + self.ctx_drop(0.5 * (c1 + c2))) * m_float

        attn_logits = self.attn_heads(h).masked_fill(~mask.unsqueeze(-1), -1e9)
        attn_w = F.softmax(attn_logits, dim=1)
        head_w = F.softmax(self.head_mix, dim=0).view(1, 1, -1)
        comb = (attn_w * head_w).sum(dim=-1)
        h_attn = self.attn_out_norm((h * comb.unsqueeze(-1)).sum(dim=1))

        contrib = torch.sigmoid(self.add_gate(h)) * F.silu(self.add_val(h)) * m_float
        raw_sum = contrib.sum(dim=1)
        h_add = self.add_norm(torch.sign(raw_sum) * torch.log1p(raw_sum.abs()))

        h_max = self.max_norm(self.max_proj(h).masked_fill(~mask.unsqueeze(-1), -1e9).amax(dim=1))
        return self.head(torch.cat([h_attn, h_add, h_max, g_feats], dim=-1)).squeeze(-1)


def _s2_eval_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    r = float(pearsonr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
    rho = float(spearmanr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
    r2 = float(r2_score(y, p))
    yb = (y < -0.05).astype(int)
    auroc = float(roc_auc_score(yb, -p)) if (0 < yb.sum() < len(yb)) else 0.5
    return {
        "pearson_r": r,
        "spearman_rho": rho,
        "r2": r2,
        "r2_retention_pct": float(100.0 * r2 / (r * r)) if (r * r > 1e-8 and r2 > 0) else 0.0,
        "rmse": math.sqrt(float(mean_squared_error(y, p))),
        "auroc": auroc,
    }


def _train_3seed_ablation(
    name: str,
    model_factory,
    tr_csr: dict,
    va_csr: dict,
    te_csr: dict,
    y_test: np.ndarray,
    disj_mask: np.ndarray,
    device: torch.device,
) -> dict:
    t0 = time.monotonic()
    ds_tr, ds_va, ds_te = CSRUTRDataset(tr_csr), CSRUTRDataset(va_csr), CSRUTRDataset(te_csr)
    tr_loader = DataLoader(ds_tr, batch_size=256, shuffle=True, collate_fn=make_csr_collate_fn(ds_tr))
    va_loader = DataLoader(ds_va, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_va))
    te_loader = DataLoader(ds_te, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_te))

    seed_preds = []
    n_params = 0
    for s in (42, 43, 44):
        set_seed(s)
        model = model_factory().to(device)
        n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=2e-5)
        crit = nn.MSELoss()
        best_r, best_sd = -1e9, None
        for _ in range(1, 21):
            model.train()
            for xb, mb, gb, yb in tr_loader:
                opt.zero_grad(set_to_none=True)
                out = model(xb.to(device), mb.to(device), gb.to(device))
                pred = out[0] if isinstance(out, tuple) else out
                loss = crit(pred, yb.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            vp_l, vt_l = [], []
            with torch.no_grad():
                for xb, mb, gb, yb in va_loader:
                    out = model(xb.to(device), mb.to(device), gb.to(device))
                    pred = out[0] if isinstance(out, tuple) else out
                    vp_l.append(pred.cpu().numpy())
                    vt_l.append(yb.numpy())
            vp, vt = np.concatenate(vp_l), np.concatenate(vt_l)
            vr = float(pearsonr(vt, vp)[0]) if np.std(vp) > 1e-12 else 0.0
            if vr > best_r:
                best_r = vr
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        assert best_sd is not None
        model.load_state_dict(best_sd)
        model.eval()
        tp_l = []
        with torch.no_grad():
            for xb, mb, gb, _ in te_loader:
                out = model(xb.to(device), mb.to(device), gb.to(device))
                pred = out[0] if isinstance(out, tuple) else out
                tp_l.append(pred.cpu().numpy())
        tp = np.concatenate(tp_l).astype(np.float64)
        seed_preds.append(tp)
        print(
            f"  [Abl {name}] Seed {s}: val_r={best_r:.4f} | test_r={pearsonr(y_test, tp)[0]:.4f} "
            f"| disj_r={pearsonr(y_test[disj_mask], tp[disj_mask])[0]:.4f}",
            flush=True,
        )

    ens_pred = np.mean(seed_preds, axis=0)
    per_seed_full = [_s2_eval_metrics(y_test, sp) for sp in seed_preds]
    per_seed_disj = [_s2_eval_metrics(y_test[disj_mask], sp[disj_mask]) for sp in seed_preds]
    res = {
        "n_params": n_params,
        "seconds": round(time.monotonic() - t0, 1),
        "full": _s2_eval_metrics(y_test, ens_pred),
        "strictly_utr_disjoint": _s2_eval_metrics(y_test[disj_mask], ens_pred[disj_mask]),
        "per_seed_full": per_seed_full,
        "per_seed_disj": per_seed_disj,
        "full_r_mean_sd": [float(np.mean([m["pearson_r"] for m in per_seed_full])), float(np.std([m["pearson_r"] for m in per_seed_full]))],
        "disj_r_mean_sd": [float(np.mean([m["pearson_r"] for m in per_seed_disj])), float(np.std([m["pearson_r"] for m in per_seed_disj]))],
    }
    print(
        f"  [Abl {name}] 3-Seed Ens ({res['seconds']}s): "
        f"Full r={res['full']['pearson_r']:.4f} rho={res['full']['spearman_rho']:.4f} R2={res['full']['r2']:.4f} | "
        f"Disj r={res['strictly_utr_disjoint']['pearson_r']:.4f} rho={res['strictly_utr_disjoint']['spearman_rho']:.4f} R2={res['strictly_utr_disjoint']['r2']:.4f}",
        flush=True,
    )
    return res


def _encode_csr_with_random_stage1(vienna_path: Path, nograph_rand: nn.Module, duplex_rand: nn.Module, bayes_shift: float, device: torch.device) -> dict:
    pre = torch.load(vienna_path, map_location="cpu", weights_only=False)
    offsets = pre["offsets"]
    all_t_tok = pre["t_tok"]
    all_m_tok = pre["m_tok"]
    win_local_meta = pre["win_local_meta"]
    all_stem_bits = pre["stem_bits"]
    global_feats = pre["global_feats"].copy()
    n_pairs = len(offsets) - 1
    total_win = int(offsets[-1])

    emb_f16 = np.empty((total_win, 256), dtype=np.float16)
    aux_f16 = np.empty((total_win, 10), dtype=np.float16)
    enc_bs = 4096 if device.type == "cuda" else 512

    with torch.no_grad():
        for s in range(0, total_win, enc_bs):
            e = min(total_win, s + enc_bs)
            stem_np = unpack_stem_bits(all_stem_bits[s:e])
            open_frac = 1.0 - stem_np.mean(axis=1)
            t_b = torch.from_numpy(all_t_tok[s:e]).to(device=device, dtype=torch.long)
            m_b = torch.from_numpy(all_m_tok[s:e]).to(device=device, dtype=torch.long)
            st_b = torch.from_numpy(stem_np).to(device=device, dtype=torch.float32)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                d_emb = nograph_rand.encode_duplex(t_b, m_b, st_b)
                z_dup = duplex_rand(t_b, m_b, st_b)
            d_emb_np = d_emb.float().cpu().numpy()
            z_np = z_dup.float().cpu().numpy()

            p_bayes = 1.0 / (1.0 + np.exp(-(z_np - bayes_shift)))
            p_clip = np.clip(p_bayes, 1e-6, 1.0 - 1e-6)
            neg_log_surv = -np.log(1.0 - p_clip)

            emb_f16[s:e] = d_emb_np.astype(np.float16)
            aux_f16[s:e] = np.column_stack([
                z_np, p_bayes, neg_log_surv,
                win_local_meta[s:e, 0], win_local_meta[s:e, 1], win_local_meta[s:e, 2], win_local_meta[s:e, 3],
                open_frac, win_local_meta[s:e, 4], win_local_meta[s:e, 5],
            ]).astype(np.float16)

    neg_log_surv_all = aux_f16[:, 2].astype(np.float32)
    for i in range(n_pairs):
        s, e = int(offsets[i]), int(offsets[i + 1])
        global_feats[i, 2] = float(neg_log_surv_all[s:e].sum())

    return {
        "offsets": offsets,
        "emb_f16": emb_f16,
        "aux_f16": aux_f16,
        "global_feats": global_feats,
        "labels": pre["labels"],
    }


def run_new_stage2_ablations(device: torch.device) -> dict:
    print("[Diag 3] Running 3-seed Stage-2 ablations: No_10D_Aux & Random_Stage1_Weights...", flush=True)
    df_s2 = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
    y_test = df_s2["log2fc"].to_numpy(dtype=np.float64)
    disj_mask = df_s2["is_utr_disjoint"].to_numpy(dtype=bool)

    # 3A: No_10D_Aux on exact frozen pretrained Stage-1 CSR caches
    tr_csr = torch.load(ART_DIR / "stage2_agarwal_train_csr.pt", map_location="cpu", weights_only=False)
    va_csr = torch.load(ART_DIR / "stage2_agarwal_val_csr.pt", map_location="cpu", weights_only=False)
    te_csr = torch.load(ART_DIR / "stage2_mcgeary_test_csr.pt", map_location="cpu", weights_only=False)
    res_no_aux = _train_3seed_ablation(
        "No_10D_Aux",
        lambda: No10DAuxGeoTarget3UTRNet(hidden_dim=192, num_heads=4, dropout=0.20),
        tr_csr, va_csr, te_csr, y_test, disj_mask, device,
    )
    del tr_csr, va_csr, te_csr

    # 3B: Random_Stage1_Weights (untrained random NoGraph + DuplexOnly encoders over exact Vienna precomp)
    set_seed(999)
    ng_rand = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device).eval()
    dp_rand = DuplexOnlyModel(dropout=0.25).to(device).eval()
    for p in list(ng_rand.parameters()) + list(dp_rand.parameters()):
        p.requires_grad_(False)
    _, bayes_shift = load_dynamic_bayes_shift()

    t_re = time.monotonic()
    tr_rand = _encode_csr_with_random_stage1(ART_DIR / "stage2_agarwal_train_csr_vienna.pt", ng_rand, dp_rand, bayes_shift, device)
    va_rand = _encode_csr_with_random_stage1(ART_DIR / "stage2_agarwal_val_csr_vienna.pt", ng_rand, dp_rand, bayes_shift, device)
    te_rand = _encode_csr_with_random_stage1(ART_DIR / "stage2_mcgeary_test_csr_vienna.pt", ng_rand, dp_rand, bayes_shift, device)
    print(f"  [Abl Random_Stage1_Weights] Encoded all 3 splits with untrained Stage-1 in {time.monotonic()-t_re:.1f}s", flush=True)

    res_rand_s1 = _train_3seed_ablation(
        "Random_Stage1_Weights",
        lambda: GeoTarget3UTRRepressionNet(in_dim=266, hidden_dim=192, num_heads=4, dropout=0.20),
        tr_rand, va_rand, te_rand, y_test, disj_mask, device,
    )
    del tr_rand, va_rand, te_rand
    return {"No_10D_Aux": res_no_aux, "Random_Stage1_Weights": res_rand_s1}


# ---------------------------------------------------------------------------
# 4. Actual Wall-Clock Stage-2 Full-UTR Latency (1 kb / 2 kb / 3 kb)
# ---------------------------------------------------------------------------

def run_stage2_wallclock_latency(device: torch.device) -> dict:
    print("[Diag 4] Measuring actual wall-clock Stage-2 full-UTR latency on 1kb/2kb/3kb UTRs...", flush=True)
    df_s2 = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet",
                            columns=["RefSeq_ID", "miRNA", "UTR_sequence"])
    df_s2["utr_len"] = df_s2["UTR_sequence"].str.len()
    mirna_map = {
        "hsa-miR-16-5p": "UAGCAGCACGUAAAUAUUGGCG",
        "hsa-miR-106b-5p": "UAAAGUGCUGACAGUGCAGAU",
        "hsa-miR-200a-3p": "UAACACUGUCUGGUAACGAUGU",
        "hsa-miR-200b-3p": "UAAUACUGCCUGGUAAUGAUGA",
        "hsa-miR-215-5p": "AUGACCUAUGAAUUGACAGAC",
        "hsa-let-7c-5p": "UGAGGUAGUAGGUUGUAUGGUU",
        "hsa-miR-103a-3p": "AGCAGCAUUGUACAGGGCUAUGA",
    }

    # Select 10 representative real UTRs around 1,000 nt, 2,000 nt, and 3,000 nt
    brackets = {
        "1kb": (950, 1050, 2000),
        "2kb": (1950, 2050, 2000),
        "3kb_cap2kb": (2950, 3050, 2000),
        "3kb_full3kb": (2950, 3050, 3000),
    }
    unique_utrs = df_s2.drop_duplicates("RefSeq_ID").reset_index(drop=True)

    # Load frozen Stage-1 + Stage-2 models (both CPU and GPU) + miRBind2-3UTR V4
    ng_gpu = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device).eval()
    ng_gpu.load_state_dict(torch.load(STAGE1_CKPT_DIR / "nograph_student_lupi_6d_seed42.pt", map_location=device, weights_only=True))
    dp_gpu = DuplexOnlyModel(dropout=0.25).to(device).eval()
    dp_gpu.load_state_dict(torch.load(STAGE1_CKPT_DIR / "duplex_only_seed42.pt", map_location=device, weights_only=True))
    s2_gpu = GeoTarget3UTRRepressionNet(in_dim=266, hidden_dim=192, num_heads=4, dropout=0.20).to(device).eval()
    s2_gpu.load_state_dict(torch.load(STAGE2_CKPT_DIR / "geotarget_3utr_seed42.pt", map_location=device, weights_only=True))

    ng_cpu = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).eval()
    ng_cpu.load_state_dict(torch.load(STAGE1_CKPT_DIR / "nograph_student_lupi_6d_seed42.pt", map_location="cpu", weights_only=True))
    dp_cpu = DuplexOnlyModel(dropout=0.25).eval()
    dp_cpu.load_state_dict(torch.load(STAGE1_CKPT_DIR / "duplex_only_seed42.pt", map_location="cpu", weights_only=True))
    s2_cpu = GeoTarget3UTRRepressionNet(in_dim=266, hidden_dim=192, num_heads=4, dropout=0.20).eval()
    s2_cpu.load_state_dict(torch.load(STAGE2_CKPT_DIR / "geotarget_3utr_seed42.pt", map_location="cpu", weights_only=True))

    mb2_v4_gpu, mb2_ckpt = load_mirbind2_v4_model(device)
    mb2_v4_cpu, _ = load_mirbind2_v4_model(torch.device("cpu"))
    gene_params = mb2_ckpt["gene_model_params"]
    from shared import GeneLevelDataset  # type: ignore[import-not-found]

    out = {"hardware": {"gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "cpu_threads_bench": 1}, "brackets": {}}

    # Save current thread count and test CPU neural forward with 1 thread for clean per-core wall-clock
    orig_threads = torch.get_num_threads()
    mir_u = mirna_map["hsa-miR-16-5p"]
    mir_dna = mir_u.replace("U", "T")

    for bname, (lo, hi, max_len) in brackets.items():
        sub = unique_utrs[(unique_utrs["utr_len"] >= lo) & (unique_utrs["utr_len"] <= hi)].head(10)
        seqs = sub["UTR_sequence"].tolist()
        mean_len = float(sub["utr_len"].mean())

        # Slice windows (note: for 3kb_full3kb allow up to 119 windows)
        all_utr_wins = []
        for u in seqs:
            s = normalize_rna(u)[:max_len]
            starts = list(range(0, max(1, len(s) - 50 + 1), 25))
            if starts[-1] + 50 < len(s):
                starts.append(starts[-1] + 25)
            wins = [(s[st:st + 50] + "N" * max(0, 50 - len(s[st:st + 50]))) for st in starts]
            all_utr_wins.append(wins)
        n_wins_list = [len(w) for w in all_utr_wins]
        mean_wins = float(np.mean(n_wins_list))
        tot_wins = sum(n_wins_list)

        # (a) Amortizable target-only RNAfold (50-nt window alone, computed ONCE per target across all miRNAs)
        t0 = time.perf_counter()
        for wins in all_utr_wins:
            for w in wins:
                RNA.fold_compound(w).mfe()
        ms_rnafold_target_utr = 1000.0 * (time.perf_counter() - t0) / len(seqs)

        # (b) Pair-specific concat RNAfold (current Stage-2 stem_mask: 50-nt + 22-nt concat)
        t0 = time.perf_counter()
        for wins in all_utr_wins:
            for w in wins:
                RNA.fold_compound(w + mir_u).mfe()
        ms_rnafold_concat_utr = 1000.0 * (time.perf_counter() - t0) / len(seqs)

        # (c) Non-amortizable pair-specific 6D RNAduplexfold (if full Stage-1 NoGraph physics6d is computed per window)
        t0 = time.perf_counter()
        for wins in all_utr_wins:
            for w in wins:
                g_c = w.rstrip("N") if len(w.rstrip("N")) >= 8 else w.replace("N", "A")
                extract_canonical_physics_6d(g_c, mir_u)
        ms_phys6d_utr = 1000.0 * (time.perf_counter() - t0) / len(seqs)

        # Prepare representative window tensor for neural forward timing
        W = int(round(mean_wins))
        t_tok_g = torch.randint(0, 4, (W, 50), device=device, dtype=torch.long)
        m_tok_g = torch.randint(0, 4, (W, 26), device=device, dtype=torch.long)
        st_g = torch.zeros((W, 50), device=device, dtype=torch.float32)
        aux_g = torch.zeros((1, W, 10), device=device, dtype=torch.float32)
        mask_g = torch.ones((1, W), device=device, dtype=torch.bool)
        g_g = torch.zeros((1, 4), device=device, dtype=torch.float32)

        # Warmup GPU
        with torch.no_grad():
            for _ in range(5):
                emb = ng_gpu.encode_duplex(t_tok_g, m_tok_g, st_g)
                _ = dp_gpu(t_tok_g, m_tok_g, st_g)
                x_w = torch.cat([emb.unsqueeze(0), aux_g], dim=-1)
                _ = s2_gpu(x_w, mask_g, g_g)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_rep = 30
        with torch.no_grad():
            for _ in range(n_rep):
                emb = ng_gpu.encode_duplex(t_tok_g, m_tok_g, st_g)
                _ = dp_gpu(t_tok_g, m_tok_g, st_g)
                x_w = torch.cat([emb.unsqueeze(0), aux_g], dim=-1)
                _ = s2_gpu(x_w, mask_g, g_g)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_nn_gpu_utr = 1000.0 * (time.perf_counter() - t0) / n_rep

        # CPU 1-thread neural forward (GeoTarget Stage1+Stage2)
        torch.set_num_threads(1)
        t_tok_c = t_tok_g.cpu()
        m_tok_c = m_tok_g.cpu()
        st_c = st_g.cpu()
        aux_c = aux_g.cpu()
        mask_c = mask_g.cpu()
        g_c = g_g.cpu()
        with torch.no_grad():
            emb = ng_cpu.encode_duplex(t_tok_c, m_tok_c, st_c)
            _ = dp_cpu(t_tok_c, m_tok_c, st_c)
            _ = s2_cpu(torch.cat([emb.unsqueeze(0), aux_c], dim=-1), mask_c, g_c)
        t0 = time.perf_counter()
        n_rep_c = 10
        with torch.no_grad():
            for _ in range(n_rep_c):
                emb = ng_cpu.encode_duplex(t_tok_c, m_tok_c, st_c)
                _ = dp_cpu(t_tok_c, m_tok_c, st_c)
                _ = s2_cpu(torch.cat([emb.unsqueeze(0), aux_c], dim=-1), mask_c, g_c)
        ms_nn_cpu1_utr = 1000.0 * (time.perf_counter() - t0) / n_rep_c

        # miRBind2-3UTR V4: exact official GeneLevelDataset encoding + forward pass (GPU & CPU 1-thread)
        tmp_tsv = OUT_DIR / f"_tmp_lat_{bname}_{os.getpid()}.tsv"
        pd.DataFrame({
            "UTR_sequence": [s.upper().replace("U", "T") for s in seqs],
            "miRNA_sequence": [mir_dna] * len(seqs),
            "log2fc": [0.0] * len(seqs),
        }).to_csv(tmp_tsv, sep="\t", index=False)
        try:
            ds_mb2 = GeneLevelDataset(
                file_path=str(tmp_tsv),
                gene_col="UTR_sequence",
                mirna_col="miRNA_sequence",
                label_col="log2fc",
                max_gene_length=max_len,
                mirna_length=gene_params["mirna_length"],
                target_window=gene_params["target_window"],
                num_pairs=gene_params["num_pairs"],
            )
            t0 = time.perf_counter()
            items_mb2 = [ds_mb2[i] for i in range(len(ds_mb2))]
            ms_mb2_enc_utr = 1000.0 * (time.perf_counter() - t0) / len(seqs)
            sample_batch = GeneLevelDataset.collate_fn([items_mb2[0]])
        finally:
            if tmp_tsv.exists():
                tmp_tsv.unlink()

        g_oh_g = sample_batch["gene_onehot"].to(device)
        m_oh_g = sample_batch["mirna_onehot"].to(device)
        g_len_g = sample_batch["gene_length"].to(device)
        with torch.no_grad():
            for _ in range(5):
                _ = mb2_v4_gpu(g_oh_g, m_oh_g, g_len_g)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_rep):
                _ = mb2_v4_gpu(g_oh_g, m_oh_g, g_len_g)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_mb2_gpu_utr = 1000.0 * (time.perf_counter() - t0) / n_rep

        g_oh_c = sample_batch["gene_onehot"]
        m_oh_c = sample_batch["mirna_onehot"]
        g_len_c = sample_batch["gene_length"]
        with torch.no_grad():
            _ = mb2_v4_cpu(g_oh_c, m_oh_c, g_len_c)
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_rep_c):
                _ = mb2_v4_cpu(g_oh_c, m_oh_c, g_len_c)
        ms_mb2_cpu1_utr = 1000.0 * (time.perf_counter() - t0) / n_rep_c
        torch.set_num_threads(orig_threads)

        rec = {
            "n_utrs_measured": len(seqs),
            "mean_utr_len_nt": round(mean_len, 1),
            "max_len_cap_nt": max_len,
            "mean_windows": round(mean_wins, 1),
            "rnafold_target_amortizable_ms_per_utr": round(ms_rnafold_target_utr, 2),
            "rnafold_target_amortizable_ms_per_win": round(ms_rnafold_target_utr / mean_wins, 3),
            "rnafold_concat_pair_ms_per_utr": round(ms_rnafold_concat_utr, 2),
            "rnafold_concat_pair_ms_per_win": round(ms_rnafold_concat_utr / mean_wins, 3),
            "rnaduplex_6d_pair_ms_per_utr": round(ms_phys6d_utr, 2),
            "rnaduplex_6d_pair_ms_per_win": round(ms_phys6d_utr / mean_wins, 3),
            "nn_accel_device": "cuda" if device.type == "cuda" else f"cpu_{orig_threads}threads",
            "geotarget_nn_accel_ms_per_utr": round(ms_nn_gpu_utr, 3),
            "geotarget_nn_cpu1_ms_per_utr": round(ms_nn_cpu1_utr, 2),
            "geotarget_s2_total_cpu1_with_target_fold_ms": round(ms_rnafold_target_utr + ms_nn_cpu1_utr, 2),
            "geotarget_s2_total_cpu1_with_concat_fold_ms": round(ms_rnafold_concat_utr + ms_nn_cpu1_utr, 2),
            "geotarget_s2_total_cpu1_amortized_fold_ms": round(ms_nn_cpu1_utr, 2),
            "geotarget_full_s1_plus_s2_cpu1_with_6d_ms": round(ms_rnafold_target_utr + ms_phys6d_utr + ms_nn_cpu1_utr, 2),
            "geotarget_full_s1_plus_s2_accel_with_6d_ms": round(ms_rnafold_target_utr + ms_phys6d_utr + ms_nn_gpu_utr, 2),
            "mirbind2_v4_enc_ms_per_utr": round(ms_mb2_enc_utr, 3),
            "mirbind2_v4_nn_accel_ms_per_utr": round(ms_mb2_gpu_utr, 3),
            "mirbind2_v4_nn_cpu1_ms_per_utr": round(ms_mb2_cpu1_utr, 2),
            "mirbind2_v4_total_accel_ms": round(ms_mb2_enc_utr + ms_mb2_gpu_utr, 3),
            "mirbind2_v4_total_cpu1_ms": round(ms_mb2_enc_utr + ms_mb2_cpu1_utr, 2),
        }
        out["brackets"][bname] = rec
        print(
            f"  Latency[{bname:11s}, {mean_wins:5.1f} win]: "
            f"RNAfold_tgt={rec['rnafold_target_amortizable_ms_per_utr']:6.1f}ms ({rec['rnafold_target_amortizable_ms_per_win']:.2f}/w), "
            f"RNAfold_cat={rec['rnafold_concat_pair_ms_per_utr']:6.1f}ms ({rec['rnafold_concat_pair_ms_per_win']:.2f}/w), "
            f"6D_dup={rec['rnaduplex_6d_pair_ms_per_utr']:6.1f}ms ({rec['rnaduplex_6d_pair_ms_per_win']:.2f}/w), "
            f"GT_NN({rec['nn_accel_device']}/CPU1)={rec['geotarget_nn_accel_ms_per_utr']:.2f}/{rec['geotarget_nn_cpu1_ms_per_utr']:.1f}ms | "
            f"MB2_V4({rec['nn_accel_device']}/CPU1)={rec['mirbind2_v4_total_accel_ms']:.2f}/{rec['mirbind2_v4_total_cpu1_ms']:.1f}ms",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# 5. Exact Klimentova2022_test Bayes ECE (v26 & MB Stage-1 models)
# ---------------------------------------------------------------------------

def run_klimentova_bayes_ece(device: torch.device) -> dict:
    print("[Diag 5] Computing exact Klimentova2022_test Bayes ECE (raw vs shifted)...", flush=True)
    df_s1 = pd.read_parquet(STAGE1_DIR / "stage1_predictions.parquet")
    df_k = df_s1[df_s1["dataset"] == "Klimentova2022_test"].reset_index(drop=True)
    y_k = df_k["label"].to_numpy(dtype=int)

    out = {"n_samples": int(len(y_k)), "pi_test": float(y_k.mean()), "models": {}}

    # v26 models directly from stage1_predictions.parquet
    for mname, col_cal, col_raw in (
        ("v26_NoGraph_LUPI_Ensemble", "prob_NoGraph_Ensemble", "raw_prob_NoGraph_Ensemble"),
        ("v26_NoGraph_LUPI_Seed42", "prob_NoGraph_Seed42", "raw_prob_NoGraph_Seed42"),
        ("v26_DuplexOnly_Seed42", "prob_DuplexOnly", "prob_DuplexOnly"),
        ("miRBind2_Official_v5", "prob_miRBind2", "prob_miRBind2"),
        ("miRBenchCNN", "prob_miRBenchCNN", "prob_miRBenchCNN"),
    ):
        p_cal = df_k[col_cal].to_numpy(dtype=np.float64)
        p_raw = df_k[col_raw].to_numpy(dtype=np.float64)
        m_cal = evaluate_stage1_metrics(y_k, p_cal, p_raw)
        m_raw = evaluate_stage1_metrics(y_k, p_raw, p_raw)
        out["models"][mname] = {
            "aps": m_cal["aps"],
            "auroc": m_cal["auroc"],
            "brier_raw": m_raw["brier"],
            "brier_cal": m_cal["brier"],
            "ece_raw": m_raw["ece"],
            "ece_cal": m_cal["ece"],
        }

    # MB 2.17M models directly from mirbench_4set_evaluation.json
    mb_eval = json.loads((MB_DIR / "outputs" / "mirbench_4set_evaluation.json").read_text())
    for mname in ("MB_NoGraph_LUPI_Ensemble", "MB_NoGraph_LUPI_Seed42", "MB_DuplexOnly_Seed42"):
        if mname in mb_eval["cohorts"]["Klimentova2022_test"]["models"]:
            d = mb_eval["cohorts"]["Klimentova2022_test"]["models"][mname]
            out["models"][mname] = {
                "aps": d["aps"],
                "auroc": d["auroc"],
                "brier_raw": d.get("brier_raw", d["brier"]),
                "brier_cal": d["brier"],
                "ece_raw": d.get("ece_raw", d["ece"]),
                "ece_cal": d["ece"],
            }

    for k, v in out["models"].items():
        print(f"  Klimentova {k:28s}: APS={v['aps']:.4f} AUROC={v['auroc']:.4f} ECE_raw={v['ece_raw']:.4f} -> ECE_cal={v['ece_cal']:.4f} Brier_cal={v['brier_cal']:.4f}", flush=True)
    return out


def _run_single_ablation_seed(variant: str, seed: int, device: torch.device, parts_dir: Path) -> None:
    t0 = time.monotonic()
    parts_dir.mkdir(parents=True, exist_ok=True)
    pred_p = parts_dir / f"{variant}_seed{seed}.npy"
    meta_p = parts_dir / f"{variant}_seed{seed}.json"
    if pred_p.exists() and meta_p.exists():
        print(f"[Abl {variant} s{seed}] Already exists; skipping.", flush=True)
        return

    df_s2 = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
    y_test = df_s2["log2fc"].to_numpy(dtype=np.float64)
    disj_mask = df_s2["is_utr_disjoint"].to_numpy(dtype=bool)

    if variant == "No_10D_Aux":
        tr_csr = torch.load(ART_DIR / "stage2_agarwal_train_csr.pt", map_location="cpu", weights_only=False)
        va_csr = torch.load(ART_DIR / "stage2_agarwal_val_csr.pt", map_location="cpu", weights_only=False)
        te_csr = torch.load(ART_DIR / "stage2_mcgeary_test_csr.pt", map_location="cpu", weights_only=False)
        model_factory = lambda: No10DAuxGeoTarget3UTRNet(hidden_dim=192, num_heads=4, dropout=0.20)
    elif variant == "Random_Stage1_Weights":
        rc_dir = parts_dir / "rand_s1_cache"
        if (rc_dir / "rand_s1_train_csr.pt").exists() and (rc_dir / "rand_s1_val_csr.pt").exists() and (rc_dir / "rand_s1_test_csr.pt").exists():
            tr_csr = torch.load(rc_dir / "rand_s1_train_csr.pt", map_location="cpu", weights_only=False)
            va_csr = torch.load(rc_dir / "rand_s1_val_csr.pt", map_location="cpu", weights_only=False)
            te_csr = torch.load(rc_dir / "rand_s1_test_csr.pt", map_location="cpu", weights_only=False)
            print(f"[Abl {variant} s{seed}] Loaded pre-sharded untrained Stage-1 CSR cache from {rc_dir}", flush=True)
        else:
            set_seed(999)
            ng_rand = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device).eval()
            dp_rand = DuplexOnlyModel(dropout=0.25).to(device).eval()
            for p in list(ng_rand.parameters()) + list(dp_rand.parameters()):
                p.requires_grad_(False)
            _, bayes_shift = load_dynamic_bayes_shift()
            t_re = time.monotonic()
            tr_csr = _encode_csr_with_random_stage1(ART_DIR / "stage2_agarwal_train_csr_vienna.pt", ng_rand, dp_rand, bayes_shift, device)
            va_csr = _encode_csr_with_random_stage1(ART_DIR / "stage2_agarwal_val_csr_vienna.pt", ng_rand, dp_rand, bayes_shift, device)
            te_csr = _encode_csr_with_random_stage1(ART_DIR / "stage2_mcgeary_test_csr_vienna.pt", ng_rand, dp_rand, bayes_shift, device)
            print(f"[Abl {variant} s{seed}] Encoded untrained Stage-1 CSR in {time.monotonic()-t_re:.1f}s", flush=True)
        model_factory = lambda: GeoTarget3UTRRepressionNet(in_dim=266, hidden_dim=192, num_heads=4, dropout=0.20)
    else:
        raise ValueError(f"Unknown variant {variant}")

    ds_tr, ds_va, ds_te = CSRUTRDataset(tr_csr), CSRUTRDataset(va_csr), CSRUTRDataset(te_csr)
    tr_loader = DataLoader(ds_tr, batch_size=256, shuffle=True, collate_fn=make_csr_collate_fn(ds_tr))
    va_loader = DataLoader(ds_va, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_va))
    te_loader = DataLoader(ds_te, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_te))

    set_seed(seed)
    model = model_factory().to(device)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=2e-5)
    crit = nn.MSELoss()
    best_r, best_sd = -1e9, None
    for ep in range(1, 21):
        model.train()
        for xb, mb, gb, yb in tr_loader:
            opt.zero_grad(set_to_none=True)
            out = model(xb.to(device), mb.to(device), gb.to(device))
            pred = out[0] if isinstance(out, tuple) else out
            loss = crit(pred, yb.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        vp_l, vt_l = [], []
        with torch.no_grad():
            for xb, mb, gb, yb in va_loader:
                out = model(xb.to(device), mb.to(device), gb.to(device))
                pred = out[0] if isinstance(out, tuple) else out
                vp_l.append(pred.cpu().numpy())
                vt_l.append(yb.numpy())
        vp, vt = np.concatenate(vp_l), np.concatenate(vt_l)
        vr = float(pearsonr(vt, vp)[0]) if np.std(vp) > 1e-12 else 0.0
        if vr > best_r:
            best_r = vr
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20):
            print(f"  [Abl {variant} s{seed}] ep={ep}/20 val_r={vr:.4f} best={best_r:.4f} ({time.monotonic()-t0:.0f}s)", flush=True)

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    tp_l = []
    with torch.no_grad():
        for xb, mb, gb, _ in te_loader:
            out = model(xb.to(device), mb.to(device), gb.to(device))
            pred = out[0] if isinstance(out, tuple) else out
            tp_l.append(pred.cpu().numpy())
    tp = np.concatenate(tp_l).astype(np.float64)
    np.save(pred_p, tp)
    meta = {
        "variant": variant,
        "seed": seed,
        "n_params": n_params,
        "best_val_r": best_r,
        "seconds": round(time.monotonic() - t0, 1),
        "full": _s2_eval_metrics(y_test, tp),
        "strictly_utr_disjoint": _s2_eval_metrics(y_test[disj_mask], tp[disj_mask]),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[DONE Abl {variant} s{seed}] ({meta['seconds']}s) | "
        f"Full r={meta['full']['pearson_r']:.4f} R2={meta['full']['r2']:.4f} | "
        f"Disj r={meta['strictly_utr_disjoint']['pearson_r']:.4f} R2={meta['strictly_utr_disjoint']['r2']:.4f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--task",
        choices=["all", "fast", "no_aux_42", "no_aux_43", "no_aux_44", "rand_42", "rand_43", "rand_44", "merge"],
        default="all",
    )
    args = ap.parse_args()
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Round3Diag] task={args.task} | Device={device}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parts_dir = OUT_DIR / "r3_diag_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "fast":
        fast_res = {
            "webb6_restricted_wcb_cgm_v3": run_webb6_suite(),
            "zero_test_seed_ols_calibration": run_zero_seed_ols_table(),
            "stage2_wallclock_latency": run_stage2_wallclock_latency(device),
            "klimentova_bayes_ece": run_klimentova_bayes_ece(device),
            "seconds": round(time.monotonic() - t0, 1),
        }
        fp = parts_dir / "fast_diagnostics.json"
        fp.with_suffix(".json.tmp").write_text(json.dumps(fast_res, indent=2), encoding="utf-8")
        fp.with_suffix(".json.tmp").replace(fp)
        print(f"[DONE] Saved fast diagnostics -> {fp} ({fast_res['seconds']}s)", flush=True)
        return

    if args.task.startswith("no_aux_"):
        _run_single_ablation_seed("No_10D_Aux", int(args.task.split("_")[-1]), device, parts_dir)
        return

    if args.task.startswith("rand_"):
        _run_single_ablation_seed("Random_Stage1_Weights", int(args.task.split("_")[-1]), device, parts_dir)
        return

    if args.task == "merge":
        fast_res = json.loads((parts_dir / "fast_diagnostics.json").read_text())
        df_s2 = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
        y_test = df_s2["log2fc"].to_numpy(dtype=np.float64)
        disj_mask = df_s2["is_utr_disjoint"].to_numpy(dtype=bool)
        abls = {}
        for vname in ("No_10D_Aux", "Random_Stage1_Weights"):
            seed_preds = [np.load(parts_dir / f"{vname}_seed{s}.npy").astype(np.float64) for s in (42, 43, 44)]
            metas = [json.loads((parts_dir / f"{vname}_seed{s}.json").read_text()) for s in (42, 43, 44)]
            ens_p = np.mean(seed_preds, axis=0)
            per_full = [_s2_eval_metrics(y_test, sp) for sp in seed_preds]
            per_disj = [_s2_eval_metrics(y_test[disj_mask], sp[disj_mask]) for sp in seed_preds]
            abls[vname] = {
                "n_params": metas[0]["n_params"],
                "seconds": round(sum(m["seconds"] for m in metas), 1),
                "full": _s2_eval_metrics(y_test, ens_p),
                "strictly_utr_disjoint": _s2_eval_metrics(y_test[disj_mask], ens_p[disj_mask]),
                "per_seed_full": per_full,
                "per_seed_disj": per_disj,
                "full_r_mean_sd": [float(np.mean([m["pearson_r"] for m in per_full])), float(np.std([m["pearson_r"] for m in per_full]))],
                "disj_r_mean_sd": [float(np.mean([m["pearson_r"] for m in per_disj])), float(np.std([m["pearson_r"] for m in per_disj]))],
            }
            print(
                f"  [Merged {vname}] Full r={abls[vname]['full']['pearson_r']:.4f} rho={abls[vname]['full']['spearman_rho']:.4f} R2={abls[vname]['full']['r2']:.4f} | "
                f"Disj r={abls[vname]['strictly_utr_disjoint']['pearson_r']:.4f} rho={abls[vname]['strictly_utr_disjoint']['spearman_rho']:.4f} R2={abls[vname]['strictly_utr_disjoint']['r2']:.4f}",
                flush=True,
            )
        results = {
            "webb6_restricted_wcb_cgm_v3": fast_res["webb6_restricted_wcb_cgm_v3"],
            "zero_test_seed_ols_calibration": fast_res["zero_test_seed_ols_calibration"],
            "stage2_new_ablations": abls,
            "stage2_wallclock_latency": fast_res["stage2_wallclock_latency"],
            "klimentova_bayes_ece": fast_res["klimentova_bayes_ece"],
            "total_seconds": round(fast_res["seconds"] + sum(a["seconds"] for a in abls.values()), 1),
        }
        out_path = OUT_DIR / "stage2_round3_diagnostics.json"
        tmp_p = out_path.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        tmp_p.replace(out_path)
        print(f"[DONE] Merged all Round-3 diagnostics -> {out_path}", flush=True)
        return

    results = {
        "webb6_restricted_wcb_cgm_v3": run_webb6_suite(),
        "zero_test_seed_ols_calibration": run_zero_seed_ols_table(),
        "stage2_new_ablations": run_new_stage2_ablations(device),
        "stage2_wallclock_latency": run_stage2_wallclock_latency(device),
        "klimentova_bayes_ece": run_klimentova_bayes_ece(device),
        "total_seconds": round(time.monotonic() - t0, 1),
    }

    out_path = OUT_DIR / "stage2_round3_diagnostics.json"
    tmp_p = out_path.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    tmp_p.replace(out_path)
    print(f"[DONE] Saved all Round-3 diagnostics in {results['total_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
