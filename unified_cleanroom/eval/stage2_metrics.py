"""Stage 2 evaluation: Track 1 zero-shot, miRBind2 V4, TargetScan 8.0 alignment, and statistical tests."""
from __future__ import annotations

import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from unified_cleanroom.config import PROJECT_ROOT, STAGE1_CKPT_DIR, STAGE1_SEEDS
from unified_cleanroom.data.stage2_dataset import MAX_GENE_LEN, extract_utr_windows, unpack_stem_bits
from unified_cleanroom.models.geotarget_stage1 import NoGraphModel
from unified_cleanroom.models.geotarget_stage2 import (
    _ensure_mirbind2_paths,
    load_mirbind2_site_cnn_model,
    load_mirbind2_v4_model,
)

TARGETSCAN_DRIVE_CSV = (
    PROJECT_ROOT
    / "GeneExpression_Repression_Experiment"
    / "data"
    / "mirbind2_drive_preds"
    / "predictions_fillzero_20260128_123539.csv"
)
REPRESSION_THRESHOLD = -0.05


def williams_test_dependent_correlations(
    y: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
) -> dict[str, float]:
    """Two-sided Williams (1959) / Steiger t-test for H0: r(y, p1) == r(y, p2) on shared sample N."""
    n = len(y)
    r12 = float(pearsonr(y, p1)[0])
    r13 = float(pearsonr(y, p2)[0])
    r23 = float(pearsonr(p1, p2)[0])
    if (
        not (math.isfinite(r12) and math.isfinite(r13) and math.isfinite(r23))
        or abs(1.0 - r23) < 1e-12
        or n <= 3
    ):
        zero_t = 0.0
        one_p = 1.0
        return {
            "r_model1": r12 if math.isfinite(r12) else None,
            "r_model2": r13 if math.isfinite(r13) else None,
            "delta_r": (r12 - r13) if (math.isfinite(r12) and math.isfinite(r13)) else None,
            "r_between_models": r23 if math.isfinite(r23) else None,
            "t_stat": zero_t,
            "p_two_sided": one_p,
        }

    det_r = 1.0 - r12 ** 2 - r13 ** 2 - r23 ** 2 + 2.0 * r12 * r13 * r23
    denom = max(
        1e-15,
        (2.0 * (n - 1.0) / (n - 3.0)) * det_r + ((r12 + r13) ** 2 / 4.0) * ((1.0 - r23) ** 3),
    )
    t_stat = (r12 - r13) * math.sqrt((n - 1.0) * (1.0 + r23) / denom)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 3))
    return {
        "r_model1": r12,
        "r_model2": r13,
        "delta_r": r12 - r13,
        "r_between_models": r23,
        "t_stat": float(t_stat),
        "p_two_sided": p_val,
    }


def fast_delong_two_sided(
    y_true_bin: np.ndarray,
    score1: np.ndarray,
    score2: np.ndarray,
) -> dict[str, float]:
    """Fast DeLong (Sun & Xu, 2014) test for difference between two correlated ROC-AUCs."""
    yb = np.asarray(y_true_bin, dtype=int)
    pos = yb == 1
    neg = yb == 0
    m = int(pos.sum())
    n = int(neg.sum())
    if m < 2 or n < 2:
        zero_z = 0.0
        one_p = 1.0
        return {
            "auroc_1": None,
            "auroc_2": None,
            "delta_auroc": None,
            "z_stat": zero_z,
            "p_two_sided": one_p,
        }

    def _structural(sc: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        xp = sc[pos]
        xn = sc[neg]
        all_s = np.concatenate([xp, xn])
        ranks = stats.rankdata(all_s, method="average")
        rp = ranks[:m]
        rn = ranks[m:]
        rp_int = stats.rankdata(xp, method="average")
        rn_int = stats.rankdata(xn, method="average")
        v10 = (rp - rp_int) / float(n)
        v01 = 1.0 - (rn - rn_int) / float(m)
        return float(v10.mean()), v10, v01

    auc1, v10_1, v01_1 = _structural(score1)
    auc2, v10_2, v01_2 = _structural(score2)
    s10 = np.cov(v10_1, v10_2, ddof=1)
    s01 = np.cov(v01_1, v01_2, ddof=1)
    var_diff = (s10[0, 0] + s10[1, 1] - 2.0 * s10[0, 1]) / m + (
        s01[0, 0] + s01[1, 1] - 2.0 * s01[0, 1]
    ) / n
    if var_diff <= 1e-15:
        zero_z = 0.0
        one_p = 1.0
        return {
            "auroc_1": auc1,
            "auroc_2": auc2,
            "delta_auroc": auc1 - auc2,
            "z_stat": zero_z,
            "p_two_sided": one_p,
        }
    z_stat = (auc1 - auc2) / math.sqrt(var_diff)
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return {
        "auroc_1": auc1,
        "auroc_2": auc2,
        "delta_auroc": auc1 - auc2,
        "z_stat": float(z_stat),
        "p_two_sided": p_val,
    }


def _presorted_ap_setup(bin_targets: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    t_ord = bin_targets[order]
    s_ord = scores[order]
    distinct = np.flatnonzero(np.diff(s_ord))
    thresh_idx = np.append(distinct, len(bin_targets) - 1)
    return order, t_ord, thresh_idx


def _weighted_ap_from_weights(w_ord: np.ndarray, t_ord: np.ndarray, thresh_idx: np.ndarray, n_obs: int) -> float:
    tps = np.cumsum(w_ord * t_ord)[thresh_idx]
    n_pos = tps[-1]
    if n_pos <= 0 or n_pos >= n_obs:
        return float("nan")
    tot = np.cumsum(w_ord)[thresh_idx]
    valid = tot > 0
    tps_v = tps[valid]
    tot_v = tot[valid]
    precision = tps_v / tot_v
    recall = tps_v / float(n_pos)
    r_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - r_prev) * precision))


def paired_bootstrap_ap_diff(
    y_true: np.ndarray,
    pred1: np.ndarray,
    pred2: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired bootstrap difference in binary repression Average Precision (log2fc < -0.05)."""
    y_rep = (y_true < REPRESSION_THRESHOLD).astype(int)
    s1 = -pred1
    s2 = -pred2
    ap1 = float(average_precision_score(y_rep, s1))
    ap2 = float(average_precision_score(y_rep, s2))
    ord1, t1_ord, tidx1 = _presorted_ap_setup(y_rep, s1)
    ord2, t2_ord, tidx2 = _presorted_ap_setup(y_rep, s2)
    rng = np.random.default_rng(seed)
    n_obs = len(y_true)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ii = rng.integers(0, n_obs, size=n_obs)
        w = np.bincount(ii, minlength=n_obs)
        ap1_b = _weighted_ap_from_weights(w[ord1], t1_ord, tidx1, n_obs)
        ap2_b = _weighted_ap_from_weights(w[ord2], t2_ord, tidx2, n_obs)
        if math.isfinite(ap1_b) and math.isfinite(ap2_b):
            diffs[b] = ap1_b - ap2_b
        else:
            diffs[b] = 0.0
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "ap_1": ap1,
        "ap_2": ap2,
        "delta_ap": ap1 - ap2,
        "delta_ap_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_two_sided": max(p_two, 1.0 / max(1, n_boot)),
    }


def compute_stage2_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    is_calibrated_fc: bool = True,
    n_boot: int = 0,
    seed: int = 42,
) -> dict:
    """Compute Stage 2 metrics matching T2.3 (omitting uncomputed r2/rmse/mae on ZeroShot tracks)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    r_val, p_r = pearsonr(yt, yp)
    rho_val, p_rho = spearmanr(yt, yp)

    y_rep = (yt < REPRESSION_THRESHOLD).astype(int)
    rep_score = -yp
    has_two_classes = 0 < int(y_rep.sum()) < len(y_rep)
    auroc_val = float(roc_auc_score(y_rep, rep_score)) if has_two_classes else None
    ap_val = float(average_precision_score(y_rep, rep_score)) if has_two_classes else None

    res: dict = {
        "n_samples": int(len(yt)),
        "repressed_prevalence": float(y_rep.mean()),
        "binary_repression_auroc": auroc_val,
        "binary_repression_ap": ap_val,
    }
    if math.isfinite(float(r_val)) and math.isfinite(float(p_r)):
        res["pearson_r"] = float(r_val)
        res["pearson_p"] = float(p_r)
    if math.isfinite(float(rho_val)) and math.isfinite(float(p_rho)):
        res["spearman_rho"] = float(rho_val)
        res["spearman_p"] = float(p_rho)
    if is_calibrated_fc:
        mse_val = float(mean_squared_error(yt, yp))
        res["mse"] = mse_val
        res["rmse"] = float(math.sqrt(mse_val))
        res["mae"] = float(mean_absolute_error(yt, yp))
        res["r2"] = float(r2_score(yt, yp))

    if n_boot > 0 and len(yt) >= 4:
        rng = np.random.default_rng(seed)
        n_obs = len(yt)
        boot_r = np.empty(n_boot, dtype=np.float64)
        chunk = 250
        for b0 in range(0, n_boot, chunk):
            b1 = min(n_boot, b0 + chunk)
            idx = rng.integers(0, n_obs, size=(b1 - b0, n_obs))
            yb = yt[idx]
            pb = yp[idx]
            yb_c = yb - yb.mean(axis=1, keepdims=True)
            pb_c = pb - pb.mean(axis=1, keepdims=True)
            num = (yb_c * pb_c).sum(axis=1)
            den = np.sqrt((yb_c ** 2).sum(axis=1) * (pb_c ** 2).sum(axis=1))
            valid_den = den > 1e-12
            r_chunk = np.zeros_like(num)
            r_chunk[valid_den] = num[valid_den] / den[valid_den]
            boot_r[b0:b1] = r_chunk
        if np.any(np.isfinite(boot_r)) and "pearson_r" in res:
            res["pearson_r_ci95"] = [float(np.nanpercentile(boot_r, 2.5)), float(np.nanpercentile(boot_r, 97.5))]

        n_boot_rank = min(n_boot, 2000)
        y_ranks = stats.rankdata(yt)
        p_ranks = stats.rankdata(yp)
        ord_ap, t_ord_ap, tidx_ap = _presorted_ap_setup(y_rep, rep_score)
        boot_rho = np.empty(n_boot_rank, dtype=np.float64)
        boot_ap = np.empty(n_boot_rank, dtype=np.float64)
        for b in range(n_boot_rank):
            ii = rng.integers(0, n_obs, size=n_obs)
            yr = y_ranks[ii]
            pr = p_ranks[ii]
            yr_c = yr - yr.mean()
            pr_c = pr - pr.mean()
            den_r = math.sqrt(float((yr_c ** 2).sum() * (pr_c ** 2).sum()))
            boot_rho[b] = float((yr_c * pr_c).sum() / den_r) if den_r > 1e-12 else 0.0
            w_ap = np.bincount(ii, minlength=n_obs)
            boot_ap[b] = _weighted_ap_from_weights(w_ap[ord_ap], t_ord_ap, tidx_ap, n_obs)
        if np.any(np.isfinite(boot_rho)) and "spearman_rho" in res:
            res["spearman_rho_ci95"] = [float(np.nanpercentile(boot_rho, 2.5)), float(np.nanpercentile(boot_rho, 97.5))]
        if np.any(np.isfinite(boot_ap)):
            res["binary_repression_ap_ci95"] = [
                float(np.nanpercentile(boot_ap, 2.5)),
                float(np.nanpercentile(boot_ap, 97.5)),
            ]

    return res


@torch.no_grad()
def compute_track1_zeroshot_predictions(
    test_cache: dict,
    utr_seqs: list[str],
    mirna_seqs: list[str],
    bayes_log_shift: float,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Evaluate Track 1 pure zero-shot models (CanonicalSeed, DuplexOnly, 5-seed NoGraph, miRBind2 SiteCNN)."""
    offsets = test_cache["offsets"]
    n_pairs = len(offsets) - 1
    pred_seed = test_cache["canonical_seed_scores"].astype(np.float64)

    z_dup = test_cache["z_dup_all"].astype(np.float64)
    p_dup_bayes = 1.0 / (1.0 + np.exp(-(z_dup - bayes_log_shift)))

    total_win = len(z_dup)
    t_tok = test_cache["t_tok"]
    m_tok = test_cache["m_tok"]
    stem_bits = test_cache["stem_bits"]
    phys6d = test_cache["phys6d"]

    ng_models: list[NoGraphModel] = []
    for seed in STAGE1_SEEDS:
        ckpt_p = STAGE1_CKPT_DIR / f"nograph_student_lupi_6d_seed{seed}.pt"
        mod = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30)
        mod.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True))
        mod.to(device).eval()
        ng_models.append(mod)

    p_ng_s42 = np.empty(total_win, dtype=np.float64)
    p_ng_ens = np.empty(total_win, dtype=np.float64)
    bs = 4096 if device.type == "cuda" else 512

    for s in range(0, total_win, bs):
        e = min(total_win, s + bs)
        stem_np = unpack_stem_bits(stem_bits[s:e])
        t_b = torch.from_numpy(t_tok[s:e]).to(device, non_blocking=True)
        m_b = torch.from_numpy(m_tok[s:e]).to(device, non_blocking=True)
        st_b = torch.from_numpy(stem_np).to(device, non_blocking=True)
        p6_b = torch.from_numpy(phys6d[s:e]).to(device, non_blocking=True)

        seed_probs = []
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            for mod in ng_models:
                logits = mod(t_b, m_b, st_b, p6_b).float()
                probs_bayes = torch.sigmoid(logits - bayes_log_shift).cpu().numpy()
                seed_probs.append(probs_bayes)
        p_ng_s42[s:e] = seed_probs[0]
        p_ng_ens[s:e] = np.mean(seed_probs, axis=0)

    pw_model, pw_params = load_mirbind2_site_cnn_model(device)
    mir_len_pw = int(pw_params["mirna_length"])
    num_pairs_pw = int(pw_params["num_pairs"])

    nuc_map_dna = np.full(256, 4, dtype=np.int64)
    nuc_map_dna[ord("A")] = 0
    nuc_map_dna[ord("T")] = 1
    nuc_map_dna[ord("U")] = 1
    nuc_map_dna[ord("C")] = 2
    nuc_map_dna[ord("G")] = 3

    utr_dna_cache: dict[str, np.ndarray] = {}
    for u in dict.fromkeys(utr_seqs):
        wins, _, _, _ = extract_utr_windows(u)
        arrs = [nuc_map_dna[np.frombuffer(w.replace("U", "T").encode("ascii"), dtype=np.uint8)] for w in wins]
        utr_dna_cache[u] = np.stack(arrs, axis=0)

    mir_dna_cache: dict[str, np.ndarray] = {}
    for m in dict.fromkeys(mirna_seqs):
        m_dna = str(m).upper().replace("U", "T")
        m_dna = m_dna[:mir_len_pw] if len(m_dna) >= mir_len_pw else m_dna + "N" * (mir_len_pw - len(m_dna))
        mir_dna_cache[m] = nuc_map_dna[np.frombuffer(m_dna.encode("ascii"), dtype=np.uint8)]

    win_dna_idx = np.empty((total_win, 50), dtype=np.int64)
    mir_dna_idx = np.empty((total_win, mir_len_pw), dtype=np.int64)
    cur = 0
    for i in range(n_pairs):
        w_arr = utr_dna_cache[utr_seqs[i]]
        n_w = len(w_arr)
        win_dna_idx[cur:cur + n_w] = w_arr
        mir_dna_idx[cur:cur + n_w] = mir_dna_cache[mirna_seqs[i]][None, :]
        cur += n_w

    pair_mat = np.full((5, 5), num_pairs_pw, dtype=np.int64)
    p_idx = 0
    for m_i in range(4):
        for t_i in range(4):
            pair_mat[m_i, t_i] = p_idx
            p_idx += 1
    pair_mat_t = torch.from_numpy(pair_mat).to(device)

    p_mb_pw = np.empty(total_win, dtype=np.float64)
    pw_bs = 4096 if device.type == "cuda" else 512
    for s in range(0, total_win, pw_bs):
        e = min(total_win, s + pw_bs)
        t_i = torch.from_numpy(win_dna_idx[s:e]).to(device, non_blocking=True)
        m_i = torch.from_numpy(mir_dna_idx[s:e]).to(device, non_blocking=True)
        p_idx_b = pair_mat_t[m_i.unsqueeze(2), t_i.unsqueeze(1)]
        x_oh = F.one_hot(p_idx_b, num_classes=num_pairs_pw + 1).float()
        p_mb_pw[s:e] = pw_model(x_oh).squeeze(-1).cpu().numpy()

    def _agg_survival(prob_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ls_all = np.log(1.0 - np.clip(prob_vec, 1e-6, 0.9999))
        ls_act = np.where(prob_vec > 0.5, ls_all, 0.0)
        sum_act = np.empty(n_pairs, dtype=np.float64)
        max_site = np.empty(n_pairs, dtype=np.float64)
        sum_all = np.empty(n_pairs, dtype=np.float64)
        for i in range(n_pairs):
            s, e = int(offsets[i]), int(offsets[i + 1])
            sum_act[i] = ls_act[s:e].sum()
            max_site[i] = ls_all[s:e].min()
            sum_all[i] = ls_all[s:e].sum()
        return sum_act, max_site, sum_all

    pred_dup_act, pred_dup_max, _ = _agg_survival(p_dup_bayes)
    pred_ng42_act, _, _ = _agg_survival(p_ng_s42)
    pred_ngens_act, pred_ngens_max, pred_ngens_all = _agg_survival(p_ng_ens)
    pred_mb_act, pred_mb_max, _ = _agg_survival(p_mb_pw)

    return {
        "CanonicalSeed": pred_seed,
        "ZeroShot_miRBind2_SiteCNN": pred_mb_act,
        "ZeroShot_miRBind2_SiteCNN_MaxSite": pred_mb_max,
        "ZeroShot_DuplexOnly": pred_dup_act,
        "ZeroShot_DuplexOnly_MaxSite": pred_dup_max,
        "ZeroShot_GeoTarget_NoGraph_Seed42": pred_ng42_act,
        "ZeroShot_GeoTarget_NoGraph": pred_ngens_act,
        "ZeroShot_GeoTarget_NoGraph_MaxSite": pred_ngens_max,
        "ZeroShot_GeoTarget_NoGraph_AllWin": pred_ngens_all,
    }


@torch.no_grad()
def predict_mirbind2_v4(
    df_test: pd.DataFrame,
    device: torch.device,
    tmp_dir: Path,
    batch_size: int = 128,
) -> tuple[np.ndarray, float]:
    """Run official miRBind2-3UTR V4 model and return (predictions, checkpoint val_pearson)."""
    _ensure_mirbind2_paths()
    from shared import GeneLevelDataset  # type: ignore[import-not-found]

    v4_model, ckpt = load_mirbind2_v4_model(device)
    gene_params = ckpt["gene_model_params"]

    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_tsv = tmp_dir / f"_tmp_mirbind2_eval_{os.getpid()}.tsv"
    preds_v4_parts: list[np.ndarray] = []
    try:
        df_tmp = pd.DataFrame(
            {
                "UTR_sequence": df_test["UTR_sequence"].astype(str).str.upper().str.replace("U", "T", regex=False),
                "miRNA_sequence": df_test["miRNA_sequence"].astype(str).str.upper().str.replace("U", "T", regex=False),
                "log2fc": df_test["log2fc"].astype(float),
            }
        )
        df_tmp.to_csv(tmp_tsv, sep="\t", index=False)

        ds = GeneLevelDataset(
            file_path=str(tmp_tsv),
            gene_col="UTR_sequence",
            mirna_col="miRNA_sequence",
            label_col="log2fc",
            max_gene_length=MAX_GENE_LEN,
            mirna_length=gene_params["mirna_length"],
            target_window=gene_params["target_window"],
            num_pairs=gene_params["num_pairs"],
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=GeneLevelDataset.collate_fn,
        )
        for batch in loader:
            g_oh = batch["gene_onehot"].to(device, non_blocking=True)
            m_oh = batch["mirna_onehot"].to(device, non_blocking=True)
            g_len = batch["gene_length"].to(device, non_blocking=True)
            out, _ = v4_model(g_oh, m_oh, g_len)
            preds_v4_parts.append(out.view(-1).cpu().numpy())
    finally:
        if tmp_tsv.exists():
            tmp_tsv.unlink()

    preds_v4 = np.concatenate(preds_v4_parts).astype(np.float64)
    v4_val_pearson = float(ckpt.get("val_pearson", 0.0))
    return preds_v4, v4_val_pearson


def align_targetscan_from_v4(
    df_test: pd.DataFrame,
    preds_v4: np.ndarray,
    v4_val_pearson: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Unambiguously align TargetScan 8.0 predictions using precomputed miRBind2-3UTR V4 outputs."""
    df_drv = pd.read_csv(TARGETSCAN_DRIVE_CSV)
    drv_fc = df_drv["actual_fold_change"].to_numpy(dtype=np.float64)
    drv_v4 = df_drv["predicted_V4 Model - pretrained - 20260113_164412"].to_numpy(dtype=np.float64)
    drv_ts_w = df_drv["predicted_TargetScan Weighted Context++ Score"].to_numpy(dtype=np.float64)
    drv_ts_c = df_drv["predicted_TargetScan Context++ Score"].to_numpy(dtype=np.float64)

    fc_buckets: dict[int, list[int]] = {}
    for idx_d, val_fc in enumerate(drv_fc):
        fc_buckets.setdefault(int(round(val_fc * 1000)), []).append(idx_d)

    n_test = len(df_test)
    ts_weighted = np.full(n_test, np.nan, dtype=np.float64)
    ts_context = np.full(n_test, np.nan, dtype=np.float64)
    matched_mask = np.zeros(n_test, dtype=bool)
    ambiguous_discordant = 0

    y_actual = df_test["log2fc"].to_numpy(dtype=np.float64)
    for i in range(n_test):
        key = int(round(y_actual[i] * 1000))
        cand: list[int] = []
        for k_adj in (key - 1, key, key + 1):
            cand.extend(fc_buckets.get(k_adj, []))
        if not cand:
            continue
        cand_arr = np.array(cand, dtype=np.int64)
        ok = (np.abs(drv_fc[cand_arr] - y_actual[i]) <= 1e-5) & (
            np.abs(drv_v4[cand_arr] - preds_v4[i]) <= 5e-4
        )
        hits = cand_arr[ok]
        if len(hits) == 0:
            continue
        if len(hits) == 1:
            ts_weighted[i] = drv_ts_w[hits[0]]
            ts_context[i] = drv_ts_c[hits[0]]
            matched_mask[i] = True
        else:
            if np.ptp(drv_ts_w[hits]) <= 1e-6 and np.ptp(drv_ts_c[hits]) <= 1e-6:
                best_h = hits[int(np.argmin(np.abs(drv_v4[hits] - preds_v4[i])))]
                ts_weighted[i] = drv_ts_w[best_h]
                ts_context[i] = drv_ts_c[best_h]
                matched_mask[i] = True
            else:
                ambiguous_discordant += 1

    align_stats = {
        "n_test_total": int(n_test),
        "n_targetscan_unambiguously_aligned": int(matched_mask.sum()),
        "aligned_fraction": float(matched_mask.mean()),
        "n_ambiguous_discordant_excluded": int(ambiguous_discordant),
        "mirbind2_v4_agarwal_val_pearson_from_ckpt": float(v4_val_pearson),
    }
    return ts_weighted, ts_context, matched_mask, align_stats


@torch.no_grad()
def align_targetscan_and_predict_mirbind2_v4(
    df_test: pd.DataFrame,
    device: torch.device,
    tmp_dir: Path,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run official miRBind2-3UTR V4 and unambiguously align TargetScan 8.0 predictions."""
    preds_v4, v4_val_pearson = predict_mirbind2_v4(
        df_test=df_test,
        device=device,
        tmp_dir=tmp_dir,
        batch_size=batch_size,
    )
    ts_weighted, ts_context, matched_mask, align_stats = align_targetscan_from_v4(
        df_test=df_test,
        preds_v4=preds_v4,
        v4_val_pearson=v4_val_pearson,
    )
    return preds_v4, ts_weighted, ts_context, matched_mask, align_stats
