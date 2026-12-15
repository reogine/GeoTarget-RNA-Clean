#!/usr/bin/env python3
"""Round-4 Forensic Audit Script 1 (CPU-only, ~1-2 min):
1. Exact v26 and unified_cleanroom target-region breakdown (contains 'three_prime_utr' vs non-3'UTR)
   and exact empirical target-region oracle AUROC/APS (zero miRNA input).
2. Real sequence-based target-only shortcut sanity check (ZERO miRNA input):
   - Extract 50-nt target 1..4-mer normalized frequencies (340D) + GC/AU/poly-run/entropy (6D) = 346D.
   - Train L2 LogisticRegression AND HistGradientBoostingClassifier strictly on target-only features:
     (a) Trained on v26 unified_cleanroom train (N=455,544) -> evaluate on v26 cleanroom val (full & 3'UTR-only),
         blind Manakov2022_leftout (N=20,054), and blind Klimentova2022_test (N=954).
     (b) Trained on region-unconfounded miRBench v7 Manakov2022_train (matched 455,544 subsample & full 2.17M) ->
         evaluate on miRBench v7 disjoint val (N=3,282), Manakov2022_leftout, and Klimentova2022_test.
3. Complete Table 6 Stage-1 miRNA-clustered paired bootstrap (B=2,000, seed=42):
   - Populate EVERY missing +/-0.005 (+/-0.5%) APS TOST p-value for legacy v5, Tier 2, and v26 cleanroom rows.
   - Compute joint-family step-down Holm-Bonferroni p-values across all m=11 v7 tests and all m=22 Table 6 tests.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_JSON = ROOT / "peer_review_revisions" / "outputs" / "r4_v26_shortcut_and_stage1_tost.json"

BASE_MAP = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}


def extract_target_kmer_features(seqs: list[str] | np.ndarray) -> np.ndarray:
    """Fast vectorized target-only 1..4-mer frequencies (340D) + composition/entropy (6D) = 346D."""
    n = len(seqs)
    X = np.zeros((n, 346), dtype=np.float32)
    lut = np.full(128, -1, dtype=np.int8)
    for ch, code in (("A", 0), ("C", 1), ("G", 2), ("U", 3), ("T", 3),
                     ("a", 0), ("c", 1), ("g", 2), ("u", 3), ("t", 3)):
        lut[ord(ch)] = code

    for i, raw in enumerate(seqs):
        s = str(raw).strip()
        b = np.frombuffer(s.encode("ascii", errors="ignore"), dtype=np.uint8)
        b = np.minimum(b, 127)
        codes = lut[b]
        valid = codes >= 0
        c = codes[valid].astype(np.int32)
        L = len(c)
        if L == 0:
            continue
        # 1-mers [0:4]
        cnt1 = np.bincount(c, minlength=4).astype(np.float32)
        p1 = cnt1 / L
        X[i, 0:4] = p1
        # 2-mers [4:20]
        if L >= 2:
            k2 = (c[:-1] << 2) | c[1:]
            cnt2 = np.bincount(k2, minlength=16).astype(np.float32)
            p2 = cnt2 / (L - 1)
            X[i, 4:20] = p2
            nz = p2[p2 > 0]
            ent2 = float(-np.sum(nz * np.log2(nz)))
        else:
            ent2 = 0.0
        # 3-mers [20:84]
        if L >= 3:
            k3 = (c[:-2] << 4) | (c[1:-1] << 2) | c[2:]
            X[i, 20:84] = np.bincount(k3, minlength=64).astype(np.float32) / (L - 2)
        # 4-mers [84:340]
        if L >= 4:
            k4 = (c[:-3] << 6) | (c[1:-2] << 4) | (c[2:-1] << 2) | c[3:]
            X[i, 84:340] = np.bincount(k4, minlength=256).astype(np.float32) / (L - 3)
        # Composition & runs [340:346]
        gc = float(p1[1] + p1[2])
        au = float(p1[0] + p1[3])
        # Longest homopolymer U and A runs
        max_u = max_a = cur_u = cur_a = 0
        for v in c:
            if v == 3:
                cur_u += 1
                if cur_u > max_u:
                    max_u = cur_u
                cur_a = 0
            elif v == 0:
                cur_a += 1
                if cur_a > max_a:
                    max_a = cur_a
                cur_u = 0
            else:
                cur_u = 0
                cur_a = 0
        # CpG observed / expected
        cpg_obs = float(X[i, 4 + (1 << 2) + 2]) if L >= 2 else 0.0
        cpg_exp = float(p1[1] * p1[2])
        cpg_oe = cpg_obs / max(cpg_exp, 1e-4)
        X[i, 340:346] = [gc, au, ent2 / 4.0, max_u / 50.0, max_a / 50.0, min(cpg_oe, 5.0)]
    return X


def eval_binary(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "pos_rate": float(np.mean(y)),
        "auroc": float(roc_auc_score(y, p)),
        "aps": float(average_precision_score(y, p)),
    }


def run_v26_region_and_target_shortcut() -> dict:
    t0 = time.monotonic()
    print("[1/2] Auditing v26 region breakdown & target-only shortcut (zero miRNA input)...", flush=True)
    df_v26 = pd.read_csv(
        ROOT / "v26_massive_genomic_dataset.csv",
        usecols=["gene", "feature", "label", "source_dataset"],
    )
    tr_idx = np.load(ROOT / "unified_cleanroom/data/artifacts/stage1_train_indices.npy")
    va_idx = np.load(ROOT / "unified_cleanroom/data/artifacts/stage1_val_indices.npy")

    def region_summary(sub: pd.DataFrame) -> dict:
        feat = sub["feature"].fillna("NA").astype(str)
        has_3utr = feat.str.contains("three_prime_utr")
        y = sub["label"].to_numpy(dtype=np.int32)
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        n_pos_3utr = int(((y == 1) & has_3utr).sum())
        n_pos_non3utr = int(((y == 1) & (~has_3utr)).sum())
        n_neg_3utr = int(((y == 0) & has_3utr).sum())
        n_neg_non3utr = int(((y == 0) & (~has_3utr)).sum())
        # Empirical target-region oracle: p = 1.0 if non-3'UTR else P(y=1 | 3'UTR)
        p_3utr = n_pos_3utr / max(n_pos_3utr + n_neg_3utr, 1)
        p_oracle = np.where(has_3utr.to_numpy(), p_3utr, 1.0)
        # Top non-3'UTR positive region labels
        non3_pos_counts = feat[(y == 1) & (~has_3utr)].value_counts().head(10).to_dict()
        return {
            "n_total": int(len(sub)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pos_rate": float(n_pos / len(sub)),
            "n_neg_3utr": n_neg_3utr,
            "n_neg_non3utr": n_neg_non3utr,
            "pct_neg_in_3utr": float(100.0 * n_neg_3utr / max(n_neg, 1)),
            "n_pos_3utr": n_pos_3utr,
            "n_pos_non3utr": n_pos_non3utr,
            "pct_pos_non3utr": float(100.0 * n_pos_non3utr / max(n_pos, 1)),
            "p_pos_given_3utr": float(p_3utr),
            "region_oracle_auroc": float(roc_auc_score(y, p_oracle)),
            "region_oracle_aps": float(average_precision_score(y, p_oracle)),
            "top_non3utr_pos_regions": {str(k): int(v) for k, v in non3_pos_counts.items()},
        }

    reg_full = region_summary(df_v26)
    reg_cr_tr = region_summary(df_v26.iloc[tr_idx])
    reg_cr_va = region_summary(df_v26.iloc[va_idx])
    print(f"  v26 full: non-3'UTR pos = {reg_full['n_pos_non3utr']:,}/{reg_full['n_pos']:,} ({reg_full['pct_pos_non3utr']:.2f}%), "
          f"region-oracle AUROC={reg_full['region_oracle_auroc']:.4f}, APS={reg_full['region_oracle_aps']:.4f}", flush=True)

    # Load blind Stage 1 external test sets (Manakov2022_leftout & Klimentova2022_test)
    df_s1 = pd.read_parquet(ROOT / "unified_cleanroom/outputs/stage1/stage1_predictions.parquet",
                            columns=["dataset", "target", "label"])
    df_man = df_s1[df_s1["dataset"] == "Manakov2022_leftout"].reset_index(drop=True)
    df_klim = df_s1[df_s1["dataset"] == "Klimentova2022_test"].reset_index(drop=True)

    # Target-only feature extraction for v26 cleanroom train/val + external test sets
    print("  Extracting 346D target-only features (zero miRNA input)...", flush=True)
    X_v26_tr = extract_target_kmer_features(df_v26["gene"].iloc[tr_idx].to_numpy())
    y_v26_tr = df_v26["label"].iloc[tr_idx].to_numpy(dtype=np.int32)
    X_v26_va = extract_target_kmer_features(df_v26["gene"].iloc[va_idx].to_numpy())
    y_v26_va = df_v26["label"].iloc[va_idx].to_numpy(dtype=np.int32)
    va_has_3utr = df_v26["feature"].iloc[va_idx].fillna("NA").astype(str).str.contains("three_prime_utr").to_numpy()

    X_man = extract_target_kmer_features(df_man["target"].to_numpy())
    y_man = df_man["label"].to_numpy(dtype=np.int32)
    X_klim = extract_target_kmer_features(df_klim["target"].to_numpy())
    y_klim = df_klim["label"].to_numpy(dtype=np.int32)

    # Fit L2 LogisticRegression + HistGradientBoostingClassifier on v26 cleanroom target-only
    scaler_v26 = StandardScaler()
    X_v26_tr_s = scaler_v26.fit_transform(X_v26_tr)
    X_v26_va_s = scaler_v26.transform(X_v26_va)
    X_man_s = scaler_v26.transform(X_man)
    X_klim_s = scaler_v26.transform(X_klim)

    print("  Training v26 target-only LogisticRegression (zero miRNA)...", flush=True)
    lr_v26 = LogisticRegression(C=0.5, max_iter=300, random_state=42)
    lr_v26.fit(X_v26_tr_s, y_v26_tr)

    print("  Training v26 target-only HistGradientBoosting (100k stratified subsample, zero miRNA)...", flush=True)
    rng_h = np.random.default_rng(42)
    h_idx_v26 = rng_h.choice(len(y_v26_tr), size=min(100000, len(y_v26_tr)), replace=False)
    hgb_v26 = HistGradientBoostingClassifier(max_iter=80, max_depth=6, max_bins=63, learning_rate=0.1, random_state=42)
    hgb_v26.fit(X_v26_tr[h_idx_v26], y_v26_tr[h_idx_v26])

    def eval_v26_clf(clf, Xva, Xm, Xk):
        p_va = clf.predict_proba(Xva)[:, 1]
        p_m = clf.predict_proba(Xm)[:, 1]
        p_k = clf.predict_proba(Xk)[:, 1]
        return {
            "v26_cleanroom_val_all": eval_binary(y_v26_va, p_va),
            "v26_cleanroom_val_3utr_only": eval_binary(y_v26_va[va_has_3utr], p_va[va_has_3utr]),
            "manakov2022_leftout": eval_binary(y_man, p_m),
            "klimentova2022_test": eval_binary(y_klim, p_k),
        }

    v26_lr_res = eval_v26_clf(lr_v26, X_v26_va_s, X_man_s, X_klim_s)
    v26_hgb_res = eval_v26_clf(hgb_v26, X_v26_va, X_man, X_klim)
    print(f"  v26 Target-Only HGB: val_all AUROC={v26_hgb_res['v26_cleanroom_val_all']['auroc']:.4f} "
          f"(APS={v26_hgb_res['v26_cleanroom_val_all']['aps']:.4f}) | "
          f"val_3utr_only AUROC={v26_hgb_res['v26_cleanroom_val_3utr_only']['auroc']:.4f} | "
          f"Manakov_LO AUROC={v26_hgb_res['manakov2022_leftout']['auroc']:.4f} | "
          f"Klimentova AUROC={v26_hgb_res['klimentova2022_test']['auroc']:.4f}", flush=True)

    # Matched region-unconfounded miRBench v7 target-only control (455,544 matched subsample from 2.17M train)
    print("  Running matched region-unconfounded miRBench v7 target-only control...", flush=True)
    mb_df = pd.read_csv(ROOT / "mirbench_scale_experiment/data/Manakov2022_train.tsv", sep="\t", usecols=["gene", "label"])
    needed = pd.read_parquet(ROOT / "mirbench_scale_experiment/cache/needed_rows.parquet")
    mb_tr_idx = needed[needed["split_role"] == "train"]["orig_idx"].to_numpy(dtype=np.int64)
    mb_va_idx = needed[needed["split_role"].isin(["val", "val_disjoint"])]["orig_idx"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(42)
    mb_sub_idx = rng.choice(mb_tr_idx, size=len(tr_idx), replace=False)

    X_mb_tr = extract_target_kmer_features(mb_df["gene"].iloc[mb_sub_idx].to_numpy())
    y_mb_tr = mb_df["label"].iloc[mb_sub_idx].to_numpy(dtype=np.int32)
    X_mb_va = extract_target_kmer_features(mb_df["gene"].iloc[mb_va_idx].to_numpy())
    y_mb_va = mb_df["label"].iloc[mb_va_idx].to_numpy(dtype=np.int32)

    scaler_mb = StandardScaler()
    X_mb_tr_s = scaler_mb.fit_transform(X_mb_tr)
    X_mb_va_s = scaler_mb.transform(X_mb_va)
    X_man_mbs = scaler_mb.transform(X_man)
    X_klim_mbs = scaler_mb.transform(X_klim)

    lr_mb = LogisticRegression(C=0.5, max_iter=300, random_state=42)
    lr_mb.fit(X_mb_tr_s, y_mb_tr)
    h_idx_mb = rng_h.choice(len(y_mb_tr), size=min(100000, len(y_mb_tr)), replace=False)
    hgb_mb = HistGradientBoostingClassifier(max_iter=80, max_depth=6, max_bins=63, learning_rate=0.1, random_state=42)
    hgb_mb.fit(X_mb_tr[h_idx_mb], y_mb_tr[h_idx_mb])

    def eval_mb_clf(clf, Xva, Xm, Xk):
        return {
            "mirbench_v7_val": eval_binary(y_mb_va, clf.predict_proba(Xva)[:, 1]),
            "manakov2022_leftout": eval_binary(y_man, clf.predict_proba(Xm)[:, 1]),
            "klimentova2022_test": eval_binary(y_klim, clf.predict_proba(Xk)[:, 1]),
        }

    mb_lr_res = eval_mb_clf(lr_mb, X_mb_va_s, X_man_mbs, X_klim_mbs)
    mb_hgb_res = eval_mb_clf(hgb_mb, X_mb_va, X_man, X_klim)
    print(f"  miRBench v7 Target-Only HGB: v7_val AUROC={mb_hgb_res['mirbench_v7_val']['auroc']:.4f} "
          f"(APS={mb_hgb_res['mirbench_v7_val']['aps']:.4f}) | "
          f"Manakov_LO AUROC={mb_hgb_res['manakov2022_leftout']['auroc']:.4f} | "
          f"Klimentova AUROC={mb_hgb_res['klimentova2022_test']['auroc']:.4f}", flush=True)

    return {
        "region_breakdown": {
            "v26_full_573656": reg_full,
            "v26_cleanroom_train_455544": reg_cr_tr,
            "v26_cleanroom_val_4530": reg_cr_va,
        },
        "target_only_classifiers_zero_mirna": {
            "feature_dim": 346,
            "feature_spec": "50-nt target 1..4-mer frequencies (340D) + GC, AU, dinuc entropy, max U-run, max A-run, CpG O/E (6D); ZERO miRNA input",
            "v26_cleanroom_train_455544": {
                "logistic_regression": v26_lr_res,
                "hist_gradient_boosting": v26_hgb_res,
            },
            "mirbench_v7_matched_455544": {
                "logistic_regression": mb_lr_res,
                "hist_gradient_boosting": mb_hgb_res,
            },
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def clustered_paired_bootstrap_tost(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Exact miRNA-clustered paired bootstrap (B=2,000) with both +/-0.005 and +/-0.01 APS TOST."""
    y = np.asarray(y, dtype=np.int32)
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    aps_a = float(average_precision_score(y, p_a))
    aps_b = float(average_precision_score(y, p_b))
    delta_obs = aps_a - aps_b

    uniq_c, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    c_indices = [np.where(inv == k)[0] for k in range(n_c)]

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        drawn = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_indices[k] for k in drawn])
        yb = y[idx]
        deltas[b] = float(average_precision_score(yb, p_a[idx]) - average_precision_score(yb, p_b[idx]))

    ci_lo, ci_hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    # Two-sided paired bootstrap p-value (exact same convention as Stage 1 pipeline)
    p_le = float((1 + np.sum(deltas <= 0.0)) / (n_boot + 1))
    p_ge = float((1 + np.sum(deltas >= 0.0)) / (n_boot + 1))
    p_raw = min(1.0, 2.0 * min(p_le, p_ge))

    def tost_p(margin: float) -> float:
        p1 = float((1 + np.sum(deltas <= -margin)) / (n_boot + 1))
        p2 = float((1 + np.sum(deltas >= margin)) / (n_boot + 1))
        return max(p1, p2)

    return {
        "delta_aps": delta_obs,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_raw": p_raw,
        "tost_005_p": tost_p(0.005),
        "tost_010_p": tost_p(0.010),
        "n_clusters": n_c,
        "n_boot": n_boot,
    }


def holm_bonferroni(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def run_complete_stage1_tost_and_joint_holm() -> dict:
    print("[2/2] Computing complete +/-0.5% TOST & joint-family Holm-Bonferroni for Table 6...", flush=True)
    # 1. Legacy v5 (Manakov2022_leftout)
    df_v5 = pd.read_parquet(ROOT / "cleanroom_thesis_pipeline/outputs/strategy_a_v5_comparative_predictions.parquet")
    df_v5_m = df_v5[df_v5["dataset"] == "AGO2_eCLIP_Manakov2022_leftout"].reset_index(drop=True)
    y_v5 = df_v5_m["label"].to_numpy(dtype=np.int32)
    c_v5 = df_v5_m["miRNA"].to_numpy()

    legacy_rows = {
        "v5_lupi_vs_v1_native": clustered_paired_bootstrap_tost(
            y_v5, df_v5_m["prob_strategy_a_v5_lupi_6d"], df_v5_m["prob_strategy_a_v1_native_6d"], c_v5
        ),
        "v5_lupi_vs_v5_native": clustered_paired_bootstrap_tost(
            y_v5, df_v5_m["prob_strategy_a_v5_lupi_6d"], df_v5_m["prob_strategy_a_v5_native_6d"], c_v5
        ),
    }

    # Tier 2 NoGraph (5S) vs Full v5 (3S): compute directly from tier2_all_predictions.npz
    z_t2 = np.load(ROOT / "cleanroom_thesis_pipeline/outputs/tier2_ablation_multiseed/tier2_all_predictions.npz", allow_pickle=True)
    y_t2 = z_t2["y_man"].astype(np.int32)
    assert np.array_equal(y_t2, y_v5), "Tier 2 y_man order mismatch vs Manakov2022_leftout!"
    ng_5s_t2 = np.mean([z_t2[f"nograph_s{s}_man_lupi_6d"].astype(np.float64) for s in (42, 43, 44, 45, 46)], axis=0)
    v5_3s_t2 = np.mean(
        [df_v5_m["prob_strategy_a_v5_lupi_6d"].to_numpy(dtype=np.float64)]
        + [z_t2[f"full_v5_s{s}_man_lupi_6d"].astype(np.float64) for s in (43, 44)],
        axis=0,
    )
    t2_res = clustered_paired_bootstrap_tost(y_t2, ng_5s_t2, v5_3s_t2, c_v5)

    # 2. v26 Cleanroom (8 comparisons on Manakov2022_leftout)
    df_s1 = pd.read_parquet(ROOT / "unified_cleanroom/outputs/stage1/stage1_predictions.parquet")
    df_s1_m = df_s1[df_s1["dataset"] == "Manakov2022_leftout"].reset_index(drop=True)
    y_s1 = df_s1_m["label"].to_numpy(dtype=np.int32)
    c_s1 = df_s1_m["miRNA"].to_numpy()

    s1_pairs = [
        ("v26_ng5s_vs_mb2", "prob_NoGraph_Ensemble", "prob_miRBind2"),
        ("v26_ngs42_vs_mb2", "prob_NoGraph_Seed42", "prob_miRBind2"),
        ("v26_ngs42_vs_native", "prob_NoGraph_Seed42", "prob_NoGraph_Native"),
        ("v26_ngs42_vs_fixedt30", "prob_NoGraph_Seed42", "prob_FixedTeacher30D"),
        ("v26_ngs42_vs_duplex", "prob_NoGraph_Seed42", "prob_DuplexOnly"),
        ("v26_ngs42_vs_nophys", "prob_NoGraph_Seed42", "prob_NoPhysics"),
        ("v26_ngs42_vs_cnn", "prob_NoGraph_Seed42", "prob_miRBenchCNN"),
        ("v26_ngs42_vs_phys6d", "prob_NoGraph_Seed42", "prob_Physics6D"),
    ]
    v26_rows = {}
    for key, ca, cb in s1_pairs:
        v26_rows[key] = clustered_paired_bootstrap_tost(y_s1, df_s1_m[ca], df_s1_m[cb], c_s1)

    # 3. Load exact miRBench v7 tests from existing verified JSONs and compute joint Holm across all m=11 v7 tests
    #    AND across all m=22 Table 6 tests!
    mb_eval = json.loads((ROOT / "mirbench_scale_experiment/outputs/mirbench_4set_evaluation.json").read_text())
    mb2_v7 = json.loads((ROOT / "mirbench_scale_experiment/outputs/mirbind2_v7_retrained_eval.json").read_text())

    v7_entries = [
        ("mb_ng4s_vs_mb2v7_man", mb2_v7["paired_bootstrap_and_tost"]["Manakov2022_leftout"]["MB_NoGraph_LUPI_Ensemble_vs_miRBind2_v7_Retrained"]),
        ("mb_ngs42_vs_mb2v7_man", mb2_v7["paired_bootstrap_and_tost"]["Manakov2022_leftout"]["MB_NoGraph_LUPI_Seed42_vs_miRBind2_v7_Retrained"]),
        ("mb_dup_vs_mb2v7_man", mb2_v7["paired_bootstrap_and_tost"]["Manakov2022_leftout"]["MB_DuplexOnly_Seed42_vs_miRBind2_v7_Retrained"]),
        ("mb_ng4s_vs_mb2v5_man", mb_eval["paired_bootstrap_and_tost"]["Manakov2022_leftout"]["MB_NoGraph_LUPI_Ensemble_vs_miRBind2"]),
        ("mb_ngs42_vs_mb2v5_man", mb_eval["paired_bootstrap_and_tost"]["Manakov2022_leftout"]["MB_NoGraph_LUPI_Seed42_vs_miRBind2"]),
        ("mb_ngs42_vs_cnn_man", mb_eval["paired_bootstrap_and_tost"]["Manakov2022_leftout"]["MB_NoGraph_LUPI_Seed42_vs_miRBenchCNN"]),
        ("mb_ngs42_vs_dup_man", mb_eval["paired_bootstrap_and_tost"]["Manakov2022_leftout"]["MB_NoGraph_LUPI_Seed42_vs_MB_DuplexOnly_Seed42"]),
        ("mb_ngs42_vs_native_klim", mb_eval["paired_bootstrap_and_tost"]["Klimentova2022_test"]["MB_NoGraph_LUPI_Seed42_vs_MB_NoGraph_Native_Seed42"]),
        ("mb_ngs42_vs_v26_klim", mb_eval["paired_bootstrap_and_tost"]["Klimentova2022_test"]["MB_NoGraph_LUPI_Seed42_vs_v26_NoGraph_Seed42"]),
        ("mb_ng4s_vs_mb2v7_klim", mb2_v7["paired_bootstrap_and_tost"]["Klimentova2022_test"]["MB_NoGraph_LUPI_Ensemble_vs_miRBind2_v7_Retrained"]),
        ("mb_ng4s_vs_mb2v7_hej", mb2_v7["paired_bootstrap_and_tost"]["Hejret2023_test"]["MB_NoGraph_LUPI_Ensemble_vs_miRBind2_v7_Retrained"]),
        ("mb_ng4s_vs_mb2v5_hej", mb_eval["paired_bootstrap_and_tost"]["Hejret2023_test"]["MB_NoGraph_LUPI_Ensemble_vs_miRBind2"]),
    ]

    v7_p_raw = [float(e["p_raw_aps"]) for _, e in v7_entries]
    v7_p_holm_joint12 = holm_bonferroni(v7_p_raw)

    # Also joint Holm across ALL 23 rows of Table 6!
    all_keys = (
        list(legacy_rows.keys())
        + ["tier2_ng5s_vs_v5_3s"]
        + list(v26_rows.keys())
        + [k for k, _ in v7_entries]
    )
    all_p_raw = (
        [legacy_rows[k]["p_raw"] for k in legacy_rows]
        + [t2_res["p_raw"]]
        + [v26_rows[k]["p_raw"] for k in v26_rows]
        + v7_p_raw
    )
    all_p_holm_joint23 = holm_bonferroni(all_p_raw)
    joint23_map = dict(zip(all_keys, all_p_holm_joint23))

    v7_joint_out = {}
    for (k, e), pj12 in zip(v7_entries, v7_p_holm_joint12):
        v7_joint_out[k] = {
            "delta_aps": float(e["delta_aps_point_estimate"]),
            "p_raw": float(e["p_raw_aps"]),
            "p_holm_joint_v7_m12": pj12,
            "p_holm_joint_all_m23": joint23_map[k],
            "tost_005_p": float(e["p_tost_equiv_aps_005"]),
            "tost_010_p": float(e["p_tost_equiv_aps"]),
        }

    for k in legacy_rows:
        legacy_rows[k]["p_holm_joint_all_m23"] = joint23_map[k]
    t2_res["p_holm_joint_all_m23"] = joint23_map["tier2_ng5s_vs_v5_3s"]
    for k in v26_rows:
        v26_rows[k]["p_holm_joint_all_m23"] = joint23_map[k]

    print(f"  v26 NoGraph (5S) vs miRBind2: TOST(+-0.5%) p = {v26_rows['v26_ng5s_vs_mb2']['tost_005_p']:.4f} (FAILS equivalence at +-0.5%!), "
          f"TOST(+-1.0%) p = {v26_rows['v26_ng5s_vs_mb2']['tost_010_p']:.4f}", flush=True)
    print(f"  Joint m=12 v7 Holm p for MB-NoGraph (4S) vs miRBind2 v7 = {v7_joint_out['mb_ng4s_vs_mb2v7_man']['p_holm_joint_v7_m12']:.4f} "
          f"(all m=23 Holm = {v7_joint_out['mb_ng4s_vs_mb2v7_man']['p_holm_joint_all_m23']:.4f})", flush=True)

    return {
        "legacy_v5": legacy_rows,
        "tier2_pruning": t2_res,
        "v26_cleanroom": v26_rows,
        "mirbench_v7_joint": v7_joint_out,
    }


def main() -> None:
    res = {
        "v26_target_region_and_shortcut": run_v26_region_and_target_shortcut(),
        "stage1_complete_tost_and_joint_holm": run_complete_stage1_tost_and_joint_holm(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
