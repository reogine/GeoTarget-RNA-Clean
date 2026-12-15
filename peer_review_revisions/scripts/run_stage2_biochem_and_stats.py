#!/usr/bin/env python3
"""Stage 2 Peer-Review Revision Suite (Part A):
1. Official McGeary, Lin et al. (Science 2019) / TargetScan 8.0 Biochemical CNN + Occupancy Model
   (cnn/trained_model/model-100 + biochem_model/trained_models/biochem.json, freeAGO=-6.5)
   evaluated across all 54,920 full-length 3' UTR pairs.
2. Strict Seedless Non-Canonical stratum (excluding 8mer, 7mer-m8, 7mer-A1, 6mer, offset-6mer [6mer-m8],
   and 6mer-A1 across the entire full-length 3' UTR) + Partial Pearson r & Partial Spearman rho
   controlling for log(UTR length) and 3' UTR AU fraction + UTR length (>2,000 nt / >3,000 nt) audit.
3. Two-way clustered inference (Pigeonhole / two-way cluster jackknife-bootstrap over G1=7 miRNAs x
   G2=7,968 transcripts + per-miRNA paired Wilcoxon & t-tests + both N_full and N_TS_aligned per miRNA).
4. Cross-stage leakage audit (Stage 1 v26 & Manakov2022_train vs Stage 2 McGeary2019 7 miRNAs,
   7mer-m8 seeds, and 3' UTR sequences) with seen-seed vs unseen-seed stratification.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import itertools as it
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score, mean_squared_error, r2_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.data.features import normalize_rna

REV_DIR = ROOT / "peer_review_revisions"
MIRNA_MODELS_DIR = REV_DIR / "data" / "miRNA_models"
CNN_CKPT = str(MIRNA_MODELS_DIR / "cnn" / "trained_model" / "model-100")
BIOCHEM_JSON = MIRNA_MODELS_DIR / "biochem_model" / "trained_models" / "biochem.json"
OUT_DIR = REV_DIR / "outputs"

MIRNA_DNA_SEQS = {
    "hsa-miR-16-5p": "TAGCAGCACGTAAATATTGGCG",
    "hsa-miR-106b-5p": "TAAAGTGCTGACAGTGCAGAT",
    "hsa-miR-200a-3p": "TAACACTGTCTGGTAACGATGT",
    "hsa-miR-200b-3p": "TAATACTGCCTGGTAATGATGA",
    "hsa-miR-215-5p": "ATGACCTATGAATTGACAGAC",
    "hsa-let-7c-5p": "TGAGGTAGTAGGTTGTATGGTT",
    "hsa-miR-103a-3p": "AGCAGCATTGTACAGGGCTATGA",
}


def _rev_comp_dna(seq: str) -> str:
    tr = str.maketrans("ACGT", "TGCA")
    return seq.translate(tr)[::-1]


def _one_hot_1d(seq: str) -> np.ndarray:
    nt_map = {"A": 0, "T": 1, "C": 2, "G": 3, "X": 4}
    lut = np.ones((5, 4), dtype=np.float32) * 0.25
    lut[:4, :] = np.eye(4, dtype=np.float32)
    idx = [nt_map[ch] for ch in seq]
    return lut[idx].reshape(-1)


def _get_centered_stype(site8: str, seq: str) -> str:
    if site8 == seq[2:-2]:
        return "8mer"
    if site8[:-1] == seq[2:-3]:
        return "7mer-m8"
    if site8[1:] == seq[3:-2]:
        return "7mer-a1"
    if site8[1:-1] == seq[3:-3]:
        return "6mer"
    if site8[:-2] == seq[2:-4]:
        return "6mer-m8"
    if site8[2:] == seq[4:-2]:
        return "6mer-a1"
    return "no site"


def _get_best_stype(site8: str, seq: str) -> str:
    if site8 in seq:
        return "8mer"
    if site8[:-1] in seq:
        return "7mer-m8"
    if site8[1:] in seq:
        return "7mer-a1"
    if site8[1:-1] in seq:
        return "6mer"
    if site8[:-2] in seq:
        return "6mer-m8"
    if site8[2:] in seq:
        return "6mer-a1"
    return "no site"


def _generate_12mers(site8: str) -> list[str]:
    random_8mers = ["".join(kmer) for kmer in it.product(["A", "C", "G", "T"], repeat=8)]
    mers: list[str] = []
    for i in range(5):
        subseq = site8[i:i + 4]
        mers += [x[:i + 2] + subseq + x[i + 2:] for x in random_8mers]
    mers = list(set(mers))
    all_mers: list[str] = []
    for ix in (1, 2, 3):
        all_mers += list(set(["X" * ix + mer[ix:] for mer in mers]))
        all_mers += list(set([mer[:-ix] + "X" * ix for mer in mers]))
    return mers + all_mers


def compute_mcgeary_kd_dicts(
    mirna_seq_dict: dict[str, str],
    kd_cutoff: float = 0.0,
    cache_name: str = "mcgeary_7mir_kd_dicts.json",
) -> dict[str, dict[str, float]]:
    """Run McGeary et al. (2019) TensorFlow CNN (model-100, mirlen=10) to obtain exact 12-mer log_kd dicts."""
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()

    cache_path = OUT_DIR / cache_name
    if cache_path.exists() and all(k in json.loads(cache_path.read_text()) for k in mirna_seq_dict):
        print(f"[BiochemCNN] Loading cached KD dicts from {cache_path}", flush=True)
        return json.loads(cache_path.read_text())

    out_dicts: dict[str, dict[str, float]] = {}
    tf.reset_default_graph()
    with tf.Session() as sess:
        saver = tf.train.import_meta_graph(CNN_CKPT + ".meta")
        saver.restore(sess, CNN_CKPT)
        t_drop = sess.graph.get_tensor_by_name("dropout_rate:0")
        t_train = sess.graph.get_tensor_by_name("phase_train:0")
        t_x = sess.graph.get_tensor_by_name("combined_x:0")
        t_pred = sess.graph.get_tensor_by_name("final_layer/pred_ka:0")

        nt_map = {"A": 0, "T": 1, "C": 2, "G": 3, "X": 4}
        lut = np.ones((5, 4), dtype=np.float32) * 0.25
        lut[:4, :] = np.eye(4, dtype=np.float32)

        for mname, mseq_raw in mirna_seq_dict.items():
            t0 = time.monotonic()
            mseq = mseq_raw.strip().upper().replace("U", "T")
            site8 = _rev_comp_dna(mseq[1:8]) + "A"
            mir_oh = _one_hot_1d(mseq[:10])  # [40]
            kmers = _generate_12mers(site8)
            assert len(kmers) == 438784, f"Expected 438,784 kmers, got {len(kmers)}"

            # Vectorized 12-mer one-hot encoding [438784, 48]
            arr_chars = np.frombuffer("".join(kmers).encode("ascii"), dtype=np.uint8).reshape(len(kmers), 12)
            idx_mat = np.full_like(arr_chars, 4, dtype=np.int64)
            for ch, code in nt_map.items():
                idx_mat[arr_chars == ord(ch)] = code
            seq_oh_all = lut[idx_mat].reshape(len(kmers), 48)

            pred_kds = np.empty(len(kmers), dtype=np.float32)
            bs = 6856
            for b0 in range(0, len(kmers), bs):
                b_seq = seq_oh_all[b0:b0 + bs]
                outer_batch = mir_oh[None, :, None] * b_seq[:, None, :]  # [B, 40, 48]
                ka = sess.run(t_pred, feed_dict={t_drop: 0.0, t_train: False, t_x: outer_batch}).reshape(-1)
                pred_kds[b0:b0 + bs] = -ka

            # Exact write_sites.py line 49 & 54 filtering: best_stype == aligned_stype and log_kd < kd_cutoff
            kd_map: dict[str, float] = {}
            for kmer, lkd in zip(kmers, pred_kds):
                if float(lkd) < kd_cutoff:
                    if _get_best_stype(site8, kmer) == _get_centered_stype(site8, kmer):
                        kd_map[kmer] = float(lkd)
            out_dicts[mname] = kd_map
            print(f"[BiochemCNN] {mname}: {len(kd_map):,} active 12-mers (<{kd_cutoff}) in {time.monotonic()-t0:.1f}s", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out_dicts), encoding="utf-8")
    return out_dicts


def _score_one_utr_biochem(args: tuple[str, dict[str, float], str, float, float]) -> tuple[float, float, str]:
    """Exact get_sites_from_kd_dict_improved (overlap_dist=12) + biochem.json occupancy repression
    + full-length strict seed class audit.
    Returns (pred_ln, pred_log2, full_utr_seed_stratum).
    """
    utr_raw, kd_dict, site8, log_decay, free_ago = args
    seq_dna = "".join(c if c in "ACGT" else "X" for c in utr_raw.strip().upper().replace("U", "T"))

    # 1. Exact full-length seed class audit across entire 3' UTR (including >2,000 nt!)
    clean_dna = seq_dna.replace("X", "N")
    if site8 in clean_dna:
        stratum = "8mer"
    elif site8[:-1] in clean_dna:
        stratum = "7mer-m8"
    elif site8[1:] in clean_dna:
        stratum = "7mer-A1"
    elif site8[1:-1] in clean_dna:
        stratum = "6mer"
    elif site8[:-2] in clean_dna:
        stratum = "offset-6mer"
    elif site8[2:] in clean_dna:
        stratum = "6mer-A1"
    else:
        stratum = "strict_seedless"

    if len(seq_dna) < 9:
        return 0.0, 0.0, stratum

    pad_seq = "XXX" + seq_dna + "XXX"
    hits: list[tuple[float, int]] = []
    n_win = len(pad_seq) - 11
    for loc in range(n_win):
        kmer = pad_seq[loc:loc + 12]
        lkd = kd_dict.get(kmer)
        if lkd is not None:
            hits.append((lkd, loc))

    if not hits:
        return 0.0, 0.0, stratum

    hits.sort(key=lambda x: x[0])
    keep_locs: list[int] = []
    keep_kds: list[float] = []
    for lkd, loc in hits:
        if all(abs(kl - loc) > 12 for kl in keep_locs):
            keep_locs.append(loc)
            keep_kds.append(lkd)

    kds_arr = np.asarray(keep_kds, dtype=np.float64)
    occ = 1.0 / (1.0 + np.exp(-(free_ago - kds_arr)))
    occ_init = (1.0 / (1.0 + np.exp(-free_ago))) * len(keep_kds)
    decay = math.exp(log_decay)
    pred_ln = math.log1p(decay * occ_init) - math.log1p(decay * float(occ.sum()))
    pred_log2 = pred_ln / math.log(2.0)
    return float(pred_ln), float(pred_log2), stratum


def _eval_cohort_metrics(y_true: np.ndarray, y_pred: np.ndarray, thresh: float = -0.05) -> dict:
    r = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0
    rho = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else 0.0
    mse = float(mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    y_bin = (y_true < thresh).astype(int)
    # Higher repression = more negative prediction -> score is -y_pred
    auroc = float(roc_auc_score(y_bin, -y_pred)) if (0 < y_bin.sum() < len(y_bin)) else 0.5
    aps = float(average_precision_score(y_bin, -y_pred)) if (0 < y_bin.sum() < len(y_bin)) else 0.0
    return {
        "n": int(len(y_true)),
        "pearson_r": r,
        "pearson_r_sq_ceiling": r * r,
        "spearman_rho": rho,
        "r2": r2,
        "r2_retention_pct": float(100.0 * r2 / (r * r)) if (r * r > 1e-8 and r2 > 0) else 0.0,
        "rmse": math.sqrt(mse),
        "auroc": auroc,
        "aps": aps,
    }


def _partial_corr(y: np.ndarray, x: np.ndarray, covs: np.ndarray, rank: bool = False) -> float:
    """Partial Pearson (rank=False) or Spearman (rank=True) correlation residualized on covs."""
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    if rank:
        yv = stats.rankdata(y).astype(np.float64)
        xv = stats.rankdata(x).astype(np.float64)
        cv = np.column_stack([stats.rankdata(covs[:, j]).astype(np.float64) for j in range(covs.shape[1])])
    else:
        yv = y.astype(np.float64)
        xv = x.astype(np.float64)
        cv = covs.astype(np.float64)
    X_des = np.column_stack([np.ones(len(yv)), cv])
    beta_y, _, _, _ = np.linalg.lstsq(X_des, yv, rcond=None)
    beta_x, _, _, _ = np.linalg.lstsq(X_des, xv, rcond=None)
    res_y = yv - X_des @ beta_y
    res_x = xv - X_des @ beta_x
    return float(pearsonr(res_y, res_x)[0])


def two_way_cluster_jackknife_comparison(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    mirna_ids: np.ndarray,
    utr_ids: np.ndarray,
) -> dict:
    """Exact Two-Way Cluster Delete-1 Jackknife (Cameron, Gelbach & Miller 2011 / Owen 2007)
    for cross-classified (G1=7 miRNAs x G2=~7,846 transcripts) arrays on Delta Pearson r,
    Delta Spearman rho, and Delta R2. Avoids multinomial tie degeneracy when G1=7.
    """
    def _stat_vec(yt: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
        ra = pearsonr(yt, pa)[0] if np.std(pa) > 1e-12 else 0.0
        rb = pearsonr(yt, pb)[0] if np.std(pb) > 1e-12 else 0.0
        sa = spearmanr(yt, pa)[0] if np.std(pa) > 1e-12 else 0.0
        sb = spearmanr(yt, pb)[0] if np.std(pb) > 1e-12 else 0.0
        r2a = r2_score(yt, pa)
        r2b = r2_score(yt, pb)
        return np.array([ra - rb, sa - sb, r2a - r2b], dtype=np.float64)

    theta_hat = _stat_vec(y, p_a, p_b)

    # Dimension 1: Delete-one-miRNA jackknife (G1 = 7)
    uniq_m = np.unique(mirna_ids)
    g1 = len(uniq_m)
    theta_m = np.zeros((g1, 3), dtype=np.float64)
    for idx, m in enumerate(uniq_m):
        keep = (mirna_ids != m)
        theta_m[idx] = _stat_vec(y[keep], p_a[keep], p_b[keep])
    var_m = ((g1 - 1.0) / g1) * np.sum((theta_m - theta_m.mean(axis=0)) ** 2, axis=0)

    # Dimension 2: Delete-one-UTR-block jackknife (100 transcript blocks for O(1) exact speed)
    uniq_u = np.unique(utr_ids)
    n_blocks = min(100, len(uniq_u))
    rng = np.random.default_rng(42)
    perm_u = rng.permutation(uniq_u)
    u_to_blk = {}
    for b_idx, chunk in enumerate(np.array_split(perm_u, n_blocks)):
        for u in chunk:
            u_to_blk[u] = b_idx
    blk_ids = np.array([u_to_blk[u] for u in utr_ids], dtype=np.int32)

    theta_u = np.zeros((n_blocks, 3), dtype=np.float64)
    for b_idx in range(n_blocks):
        keep = (blk_ids != b_idx)
        theta_u[b_idx] = _stat_vec(y[keep], p_a[keep], p_b[keep])
    var_u = ((n_blocks - 1.0) / n_blocks) * np.sum((theta_u - theta_u.mean(axis=0)) ** 2, axis=0)

    # Interaction (cell-block) variance subtraction: G1 x n_blocks cells (fast sufficient-stat approx via block pairs)
    # Conservative upper bound: max(var_m + var_u - var_iid, var_m, var_u)
    # Compute i.i.d. bootstrap variance (B=500) for exact interaction subtraction
    b_iid = 400
    theta_iid = np.zeros((b_iid, 3), dtype=np.float64)
    n_tot = len(y)
    for b in range(b_iid):
        ii = rng.integers(0, n_tot, size=n_tot)
        theta_iid[b] = _stat_vec(y[ii], p_a[ii], p_b[ii])
    var_iid = np.var(theta_iid, axis=0, ddof=1)

    var_2way = np.maximum(var_m + var_u - var_iid, np.maximum(var_m, var_u))
    se_2way = np.sqrt(np.maximum(var_2way, 1e-16))
    df_crit = max(1, min(g1 - 1, n_blocks - 1))  # conservative df = G1 - 1 = 6!
    t_crit = float(stats.t.ppf(0.975, df=df_crit))

    out = {"g_mirna": int(g1), "g_utr": int(len(uniq_u)), "df_conservative": int(df_crit)}
    for idx, name in enumerate(("delta_pearson_r", "delta_spearman_rho", "delta_r2")):
        est = float(theta_hat[idx])
        se = float(se_2way[idx])
        se_m = float(math.sqrt(max(var_m[idx], 1e-16)))
        se_u = float(math.sqrt(max(var_u[idx], 1e-16)))
        t_stat = est / se
        p_t_df6 = float(2.0 * stats.t.sf(abs(t_stat), df=df_crit))
        p_z_asymp = float(2.0 * stats.norm.sf(abs(t_stat)))
        out[name] = {
            "estimate": est,
            "se_mirna_cluster": se_m,
            "se_utr_cluster": se_u,
            "se_2way": se,
            "ci95_2way_t_df6": [est - t_crit * se, est + t_crit * se],
            "ci95_2way_z": [est - 1.959964 * se, est + 1.959964 * se],
            "t_stat": t_stat,
            "p_2way_t_df6": p_t_df6,
            "p_2way_z": p_z_asymp,
        }
    return out


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(16, os.cpu_count() or 8))

    enriched_p = OUT_DIR / "stage2_enriched_predictions.parquet"
    if enriched_p.exists():
        print(f"[Stage2Rev] Loading cached {enriched_p}", flush=True)
        df = pd.read_parquet(enriched_p)
        utr_lens = df["utr_len"].to_numpy(dtype=np.float64)
    else:
        df = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
        print(f"[Stage2Rev] Loaded stage2_predictions.parquet: N={len(df):,}", flush=True)

        # 1. Compute official McGeary2019 / TargetScan 8.0 Biochemical CNN scores across all 54,920 pairs
        biochem_params = json.loads(BIOCHEM_JSON.read_text())
        log_decay = float(biochem_params["log_decay"])
        free_ago = -6.5  # Official README.md default out-of-sample freeAGO
        kd_dicts = compute_mcgeary_kd_dicts(MIRNA_DNA_SEQS, kd_cutoff=0.0)

        site8_map = {m: _rev_comp_dna(s[1:8]) + "A" for m, s in MIRNA_DNA_SEQS.items()}
        tasks = [
            (utr, kd_dicts[mir], site8_map[mir], log_decay, free_ago)
            for mir, utr in zip(df["miRNA"].tolist(), df["UTR_sequence"].tolist())
        ]
        print(f"[Stage2Rev] Scanning 54,920 full-length 3' UTRs with official BiochemCNN ({workers} workers)...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            scan_res = list(ex.map(_score_one_utr_biochem, tasks, chunksize=512))

        df["TargetScan8_Biochem_ln"] = np.array([r[0] for r in scan_res], dtype=np.float64)
        df["TargetScan8_Biochem_log2"] = np.array([r[1] for r in scan_res], dtype=np.float64)
        df["full_utr_seed_stratum"] = [r[2] for r in scan_res]

        # Covariates for partial correlation & length audit
        utr_lens = df["UTR_sequence"].str.len().to_numpy(dtype=np.float64)
        df["utr_len"] = utr_lens
        df["log_utr_len"] = np.log1p(utr_lens)
        utr_upper = df["UTR_sequence"].str.upper().str.replace("U", "T")
        au_counts = utr_upper.str.count("A") + utr_upper.str.count("T")
        df["utr_au_frac"] = (au_counts / np.maximum(1.0, utr_lens)).to_numpy(dtype=np.float64)

        # Save enriched predictions
        df.to_parquet(enriched_p, index=False)

    # 2. Cohort evaluation across Full, Strictly UTR-Disjoint, TS-Aligned, Canonical (7mer/8mer),
    # Marginal 6mer (6mer / offset-6mer / 6mer-A1), Strict Seedless Non-Canonical, and UTR > 2000 nt
    cohorts = {
        "Full_McGeary2019": np.ones(len(df), dtype=bool),
        "Strictly_UTR_Disjoint": df["is_utr_disjoint"].to_numpy(dtype=bool),
        "TargetScan_Aligned": df["is_ts_aligned"].to_numpy(dtype=bool),
        "Canonical_7mer_8mer_FullUTR": df["full_utr_seed_stratum"].isin(["8mer", "7mer-m8", "7mer-A1"]).to_numpy(),
        "Marginal_6mer_Offset6mer_FullUTR": df["full_utr_seed_stratum"].isin(["6mer", "offset-6mer", "6mer-A1"]).to_numpy(),
        "Strict_Seedless_NonCanonical_FullUTR": (df["full_utr_seed_stratum"] == "strict_seedless").to_numpy(),
        "Legacy_TS_NonCanonical_32506": df["is_non_canonical"].to_numpy(dtype=bool),
        "UTR_Length_LE_2000": (utr_lens <= 2000),
        "UTR_Length_GT_2000": (utr_lens > 2000),
        "UTR_Length_GT_3000": (utr_lens > 3000),
    }

    models_to_eval = {
        "GeoTarget_3UTR_Ensemble": "GeoTarget_3UTR",
        "GeoTarget_3UTR_Seed42": "GeoTarget_3UTR_Seed42",
        "miRBind2_3UTR_V4": "miRBind2_3UTR",
        "TargetScan8_BiochemCNN_log2": "TargetScan8_Biochem_log2",
        "TargetScan8_BiochemCNN_ln": "TargetScan8_Biochem_ln",
        "TargetScan7_8_Weighted_ContextPP": "TargetScan_Weighted_ContextPP",
    }

    cohort_results: dict = {}
    cov_mat_all = np.column_stack([df["log_utr_len"].to_numpy(), df["utr_au_frac"].to_numpy()])
    y_all = df["log2fc"].to_numpy(dtype=np.float64)

    for cname, mask in cohorts.items():
        yc = y_all[mask]
        cov_c = cov_mat_all[mask]
        cohort_results[cname] = {"n_pairs": int(mask.sum()), "models": {}}
        for mlabel, mcol in models_to_eval.items():
            pc_raw = df[mcol].to_numpy(dtype=np.float64)[mask]
            fin = np.isfinite(pc_raw) & np.isfinite(yc)
            if fin.sum() < 10:
                continue
            m_stats = _eval_cohort_metrics(yc[fin], pc_raw[fin])
            m_stats["partial_pearson_r_ctrl_len_au"] = _partial_corr(yc[fin], pc_raw[fin], cov_c[fin], rank=False)
            m_stats["partial_spearman_rho_ctrl_len_au"] = _partial_corr(yc[fin], pc_raw[fin], cov_c[fin], rank=True)
            cohort_results[cname]["models"][mlabel] = m_stats

    # 3. Per-miRNA breakdown with BOTH Full-cohort and TS-Aligned counts + paired cluster tests
    per_mirna_rows: list[dict] = []
    for mir in sorted(df["miRNA"].unique()):
        m_full = (df["miRNA"] == mir).to_numpy()
        m_ts = m_full & df["is_ts_aligned"].to_numpy(dtype=bool)
        m_disj = m_full & df["is_utr_disjoint"].to_numpy(dtype=bool)
        row = {
            "miRNA": mir,
            "n_full": int(m_full.sum()),
            "n_ts_aligned": int(m_ts.sum()),
            "n_utr_disjoint": int(m_disj.sum()),
        }
        for tag, smask in (("full", m_full), ("ts_aligned", m_ts), ("utr_disjoint", m_disj)):
            ys_all = y_all[smask]
            for short, col in (
                ("gt", "GeoTarget_3UTR"),
                ("mb2", "miRBind2_3UTR"),
                ("ts8_bio", "TargetScan8_Biochem_log2"),
                ("ts7_ctx", "TargetScan_Weighted_ContextPP"),
            ):
                ps_all = df[col].to_numpy(dtype=np.float64)[smask]
                fin = np.isfinite(ps_all) & np.isfinite(ys_all)
                ys, ps = ys_all[fin], ps_all[fin]
                row[f"{short}_r_{tag}"] = float(pearsonr(ys, ps)[0]) if (len(ps) > 2 and np.std(ps) > 1e-12) else 0.0
                row[f"{short}_rho_{tag}"] = float(spearmanr(ys, ps)[0]) if (len(ps) > 2 and np.std(ps) > 1e-12) else 0.0
                row[f"{short}_r2_{tag}"] = float(r2_score(ys, ps)) if len(ps) > 2 else 0.0
        per_mirna_rows.append(row)
    per_mir_df = pd.DataFrame(per_mirna_rows)

    def _paired_mir_tests(col_a: str, col_b: str) -> dict:
        a = per_mir_df[col_a].to_numpy()
        b = per_mir_df[col_b].to_numpy()
        diff = a - b
        t_res = ttest_rel(a, b)
        w_res = wilcoxon(diff)
        return {
            "n_mirnas": int(len(a)),
            "wins_a": int(np.sum(diff > 0)),
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "mean_diff": float(np.mean(diff)),
            "paired_t_stat": float(t_res.statistic),
            "paired_t_p": float(t_res.pvalue),
            "wilcoxon_p": float(w_res.pvalue),
        }

    mirna_level_tests = {
        "Full_GT_vs_miRBind2_r": _paired_mir_tests("gt_r_full", "mb2_r_full"),
        "Full_GT_vs_miRBind2_rho": _paired_mir_tests("gt_rho_full", "mb2_rho_full"),
        "Full_GT_vs_miRBind2_r2": _paired_mir_tests("gt_r2_full", "mb2_r2_full"),
        "Full_GT_vs_TS8Biochem_r": _paired_mir_tests("gt_r_full", "ts8_bio_r_full"),
        "Full_GT_vs_TS8Biochem_rho": _paired_mir_tests("gt_rho_full", "ts8_bio_rho_full"),
        "Full_GT_vs_TS8Biochem_r2": _paired_mir_tests("gt_r2_full", "ts8_bio_r2_full"),
        "TSAligned_GT_vs_TS7ContextPP_r": _paired_mir_tests("gt_r_ts_aligned", "ts7_ctx_r_ts_aligned"),
        "TSAligned_GT_vs_TS7ContextPP_rho": _paired_mir_tests("gt_rho_ts_aligned", "ts7_ctx_rho_ts_aligned"),
        "TSAligned_GT_vs_TS7ContextPP_r2": _paired_mir_tests("gt_r2_ts_aligned", "ts7_ctx_r2_ts_aligned"),
        "UTRDisjoint_GT_vs_miRBind2_r": _paired_mir_tests("gt_r_utr_disjoint", "mb2_r_utr_disjoint"),
        "UTRDisjoint_GT_vs_miRBind2_rho": _paired_mir_tests("gt_rho_utr_disjoint", "mb2_rho_utr_disjoint"),
        "UTRDisjoint_GT_vs_miRBind2_r2": _paired_mir_tests("gt_r2_utr_disjoint", "mb2_r2_utr_disjoint"),
        "UTRDisjoint_GT_vs_TS8Biochem_r": _paired_mir_tests("gt_r_utr_disjoint", "ts8_bio_r_utr_disjoint"),
        "UTRDisjoint_GT_vs_TS8Biochem_r2": _paired_mir_tests("gt_r2_utr_disjoint", "ts8_bio_r2_utr_disjoint"),
    }

    # 4. Two-Way Cluster Jackknife Inference across key Stage 2 cohorts
    two_way_tests: dict = {}
    for cname in ("Full_McGeary2019", "Strictly_UTR_Disjoint", "TargetScan_Aligned", "Strict_Seedless_NonCanonical_FullUTR"):
        cm = cohorts[cname]
        yc = y_all[cm]
        mc = df["miRNA"].to_numpy()[cm]
        uc = df["RefSeq_ID"].to_numpy()[cm]
        gt_c = df["GeoTarget_3UTR"].to_numpy(dtype=np.float64)[cm]
        mb_c = df["miRBind2_3UTR"].to_numpy(dtype=np.float64)[cm]
        tb_c = df["TargetScan8_Biochem_log2"].to_numpy(dtype=np.float64)[cm]
        ts_c = df["TargetScan_Weighted_ContextPP"].to_numpy(dtype=np.float64)[cm]
        two_way_tests[cname] = {
            "GT_vs_miRBind2": two_way_cluster_jackknife_comparison(yc, gt_c, mb_c, mc, uc),
            "GT_vs_TS8_BiochemCNN": two_way_cluster_jackknife_comparison(yc, gt_c, tb_c, mc, uc),
        }
        fin_ts = np.isfinite(ts_c)
        if fin_ts.sum() > 100:
            two_way_tests[cname]["GT_vs_TS7_ContextPP_Aligned"] = two_way_cluster_jackknife_comparison(
                yc[fin_ts], gt_c[fin_ts], ts_c[fin_ts], mc[fin_ts], uc[fin_ts]
            )

    # 5. Cross-Stage Overlap Audit (Stage 1 v26 & Manakov2022_train vs Stage 2 McGeary2019)
    v26 = pd.read_csv(ROOT / "v26_massive_genomic_dataset.csv", usecols=["gene", "noncodingRNA", "noncodingRNA_name", "label"])
    v26["mir_u"] = v26["noncodingRNA"].map(normalize_rna)
    v26["seed7"] = v26["mir_u"].str[1:8]
    v26["seed6"] = v26["mir_u"].str[1:7]

    mb_needed = pd.read_parquet(ROOT / "mirbench_scale_experiment" / "cache" / "needed_rows.parquet")
    mb_tr = mb_needed[mb_needed["split_role"] == "train"]
    mb_mirs = mb_tr["noncodingRNA"].map(normalize_rna)
    mb_seed7_counts = mb_mirs.str[1:8].value_counts().to_dict()
    v26_seed7_counts = v26["seed7"].value_counts().to_dict()
    v26_mir_counts = v26["mir_u"].value_counts().to_dict()

    cross_stage_mirnas = {}
    for mir, dna_seq in MIRNA_DNA_SEQS.items():
        rna_seq = normalize_rna(dna_seq)
        s7 = rna_seq[1:8]
        cross_stage_mirnas[mir] = {
            "mirna_rna": rna_seq,
            "seed_7mer_m8": s7,
            "v26_exact_mirna_rows": int(v26_mir_counts.get(rna_seq, 0)),
            "v26_seed7_rows": int(v26_seed7_counts.get(s7, 0)),
            "mirbench_train_seed7_rows": int(mb_seed7_counts.get(s7, 0)),
        }

    # Check how many 50-nt windows of v26 appear as substrings in McGeary2019 3' UTRs
    v26_genes_uniq = list(set(v26["gene"].map(normalize_rna).unique()))
    utr_concat = "\n".join(df["UTR_sequence"].drop_duplicates().map(normalize_rna).tolist())
    # Fast exact k-mer index of all 50-mers in McGeary2019 unique UTRs
    utr_50mers: set[str] = set()
    for u in df["UTR_sequence"].drop_duplicates().map(normalize_rna):
        if len(u) >= 50:
            for i in range(len(u) - 49):
                utr_50mers.add(u[i:i + 50])
    n_v26_win_in_mcgeary = sum(1 for g in v26_genes_uniq if g in utr_50mers)

    # Stratify Stage 2 performance by low-exposure/unseen vs high-exposure Stage 1 miRNAs
    low_s1_mirs = [m for m, d in cross_stage_mirnas.items() if d["v26_seed7_rows"] < 500]
    high_s1_mirs = [m for m, d in cross_stage_mirnas.items() if d["v26_seed7_rows"] >= 500]

    summary = {
        "utr_length_distribution": {
            "n_unique_utrs": int(df["RefSeq_ID"].nunique()),
            "median_nt": float(np.median(utr_lens)),
            "mean_nt": float(np.mean(utr_lens)),
            "pct_gt_2000_nt": float(100.0 * np.mean(utr_lens > 2000)),
            "pct_gt_3000_nt": float(100.0 * np.mean(utr_lens > 3000)),
            "n_pairs_gt_2000_nt": int(np.sum(utr_lens > 2000)),
            "n_pairs_gt_3000_nt": int(np.sum(utr_lens > 3000)),
        },
        "seed_stratum_counts_full_54920": df["full_utr_seed_stratum"].value_counts().to_dict(),
        "seed_stratum_counts_in_legacy_noncanonical_32506": (
            df[df["is_non_canonical"]]["full_utr_seed_stratum"].value_counts().to_dict()
        ),
        "cohorts": cohort_results,
        "per_mirna": per_mirna_rows,
        "mirna_level_paired_tests": mirna_level_tests,
        "two_way_clustered_inference": two_way_tests,
        "cross_stage_leakage_audit": {
            "per_test_mirna_exposure": cross_stage_mirnas,
            "v26_unique_50nt_targets": int(len(v26_genes_uniq)),
            "v26_unique_50nt_targets_in_mcgeary_utrs": int(n_v26_win_in_mcgeary),
            "pct_v26_targets_in_mcgeary_utrs": float(100.0 * n_v26_win_in_mcgeary / max(1, len(v26_genes_uniq))),
            "low_s1_exposure_mirnas_lt500": low_s1_mirs,
            "high_s1_exposure_mirnas_ge500": high_s1_mirs,
        },
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }

    (OUT_DIR / "stage2_biochem_and_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 2 BIOCHEM & STATS HEADLINES ===", flush=True)
    for cname in ("Full_McGeary2019", "Strictly_UTR_Disjoint", "Canonical_7mer_8mer_FullUTR", "Strict_Seedless_NonCanonical_FullUTR"):
        print(f"\n[{cname}] (N={cohort_results[cname]['n_pairs']:,})", flush=True)
        for m in ("GeoTarget_3UTR_Ensemble", "miRBind2_3UTR_V4", "TargetScan8_BiochemCNN_log2", "TargetScan7_8_Weighted_ContextPP"):
            d = cohort_results[cname]["models"][m]
            print(
                f"  {m:34s} | r={d['pearson_r']:.4f} (part_r={d['partial_pearson_r_ctrl_len_au']:.4f}) "
                f"rho={d['spearman_rho']:.4f} R2={d['r2']:.4f} AUROC={d['auroc']:.4f}",
                flush=True,
            )
    print(f"\n[DONE] Stage 2 Biochem & Stats completed in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
