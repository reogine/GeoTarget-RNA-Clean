#!/usr/bin/env python3
"""Round-4 Forensic Audit Script 2 (CPU-only, ~30s):
1. Align and score official TargetScan 8.0 Weighted Context++ (Summary_Counts.default_predictions.txt.zip,
   human Species ID 9606, version-stripped ENST x exact 7-mer Seed+m8, fillzero=0.0 across all transcripts
   present in TargetScan 8.0 human Gene_info.txt) on GSE140218 HEK293FT (All 12, 10 Seed-Disjoint,
   4-Axis Seed+UTR Disjoint, and 4-Axis Strict Seedless), plus matched Webb-6 WCR (B=9,999, CGM V_3)
   against GeoTarget-RNA-3UTR.
2. Compute scale-invariant Pearson r^2 alongside uncalibrated R^2 for Bioconductor scanMiR 1.12.0
   (panel-centered and raw log2) across all HeLa and HEK293FT cohorts, and record verified
   scanMiR:::.aggregate_miRNA parameterization (log2(1 + exp(b)*N_bg) - log2(1 + exp(b)*N),
   default b = 0.5735 => exp(b) = 1.7745 = 3.094x linear b).
"""
from __future__ import annotations

import json
import math
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, mean_squared_error, r2_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from peer_review_revisions.scripts.run_stage2_round3_diagnostics import (
    _pseudo_obs_for_contrast,
    webb6_restricted_wcb_cgm_v3,
)

OUT_JSON = ROOT / "peer_review_revisions" / "outputs" / "r4_hek293_ts8_and_scanmir.json"
TS8_ZIP = ROOT / "peer_review_revisions" / "data" / "ts8" / "Summary_Counts.all_predictions.txt.zip"
TS8_GENE_INFO = ROOT / "GeneExpression_Repression_Experiment" / "external" / "miRBind_2.0" / "data" / "TS8" / "Gene_info.txt"
HEK_PQ = ROOT / "peer_review_revisions" / "outputs" / "hek293ft_gse140218_predictions.parquet"
SM_JSON = ROOT / "peer_review_revisions" / "outputs" / "stage2_scanmir_benchmark.json"


def eval_reg(y: np.ndarray, p: np.ndarray, thresh: float = -0.05) -> dict:
    r = float(pearsonr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
    rho = float(spearmanr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
    r2 = float(r2_score(y, p))
    rmse = float(math.sqrt(mean_squared_error(y, p)))
    y_bin = (y <= thresh).astype(np.int32)
    auroc = float(roc_auc_score(y_bin, -p)) if len(np.unique(y_bin)) > 1 else 0.5
    aps = float(average_precision_score(y_bin, -p)) if len(np.unique(y_bin)) > 1 else 0.0
    return {
        "n": int(len(y)),
        "pearson_r": r,
        "pearson_r2": r * r,
        "spearman_rho": rho,
        "r2": r2,
        "rmse": rmse,
        "auroc": auroc,
        "aps": aps,
    }


def main() -> None:
    print("[1/2] Aligning TargetScan 8.0 Weighted Context++ on GSE140218 HEK293FT...", flush=True)
    hek = pd.read_parquet(HEK_PQ)
    hek["enst_base"] = hek["ENST"].astype(str).str.split(".").str[0]
    hek["seed7_u"] = hek["miRNA_sequence"].astype(str).str.replace("T", "U").str.slice(1, 8)

    # Human transcripts present in TargetScan 8.0 Gene_info.txt (Species ID == 9606)
    ginfo = pd.read_csv(TS8_GENE_INFO, sep="\t", usecols=["Transcript ID", "Species ID"])
    ginfo_hsa = ginfo[ginfo["Species ID"] == 9606]
    ts8_valid_ensts = set(ginfo_hsa["Transcript ID"].astype(str).str.split(".").str[0].unique())

    hek_ensts = set(hek["enst_base"].unique())
    hek_seeds = set(hek["seed7_u"].unique())
    aligned_ensts = hek_ensts & ts8_valid_ensts
    print(f"  HEK293FT unique ENSTs={len(hek_ensts):,}, aligned in TS8 human Gene_info={len(aligned_ensts):,} "
          f"({100.0 * len(aligned_ensts) / len(hek_ensts):.2f}%)", flush=True)

    # Read Summary_Counts.default_predictions.txt.zip strictly for human (9606) + our 12 seeds + our ENSTs
    with zipfile.ZipFile(TS8_ZIP) as zf:
        nm = zf.namelist()[0]
        chunks = []
        usecols = ["Transcript ID", "miRNA family", "Species ID", "Cumulative weighted context++ score", "Total context++ score"]
        for ch in pd.read_csv(zf.open(nm), sep="\t", usecols=usecols, chunksize=250_000):
            m = (ch["Species ID"] == 9606) & (ch["miRNA family"].isin(hek_seeds))
            if not m.any():
                continue
            sub = ch.loc[m].copy()
            sub["enst_base"] = sub["Transcript ID"].astype(str).str.split(".").str[0]
            sub = sub[sub["enst_base"].isin(aligned_ensts)]
            if len(sub) > 0:
                chunks.append(sub[["enst_base", "miRNA family", "Cumulative weighted context++ score", "Total context++ score"]])
    ts_df = pd.concat(chunks, ignore_index=True)
    # Deduplicate by taking minimum (most repressive) if multiple transcript versions exist
    ts_df = (
        ts_df.groupby(["enst_base", "miRNA family"], as_index=False)
        .agg({"Cumulative weighted context++ score": "min", "Total context++ score": "min"})
    )
    print(f"  Matched {len(ts_df):,} non-zero TS8 (ENST, seed7) predictions across {ts_df['miRNA family'].nunique()}/12 seeds.", flush=True)

    hek = hek.merge(
        ts_df,
        left_on=["enst_base", "seed7_u"],
        right_on=["enst_base", "miRNA family"],
        how="left",
    )
    in_ts8 = hek["enst_base"].isin(aligned_ensts).to_numpy()
    ts_w = np.full(len(hek), np.nan, dtype=np.float64)
    ts_u = np.full(len(hek), np.nan, dtype=np.float64)
    # Fillzero=0.0 strictly on TS8-aligned transcripts without a predicted canonical site
    ts_w[in_ts8] = hek.loc[in_ts8, "Cumulative weighted context++ score"].fillna(0.0).to_numpy(dtype=np.float64)
    ts_u[in_ts8] = hek.loc[in_ts8, "Total context++ score"].fillna(0.0).to_numpy(dtype=np.float64)
    hek["ts8_weighted_ctx"] = ts_w
    hek["ts8_unweighted_ctx"] = ts_u
    hek["is_ts8_aligned"] = in_ts8

    s10 = hek["is_seed_disjoint_agarwal"].to_numpy(dtype=bool)
    f4 = hek["is_4axis_disjoint_agarwal"].to_numpy(dtype=bool)
    sl = (hek["full_utr_seed_stratum"].astype(str) == "strict_seedless").to_numpy()

    cohorts = {
        "all_12_mirnas_ts_aligned": in_ts8,
        "seed_disjoint_10_mirnas_ts_aligned": in_ts8 & s10,
        "four_axis_disjoint_ts_aligned": in_ts8 & f4,
        "four_axis_strict_seedless_ts_aligned": in_ts8 & f4 & sl,
    }
    ts8_results: dict = {
        "n_unique_hek_genes": int(len(hek_ensts)),
        "n_unique_ts8_aligned_genes": int(len(aligned_ensts)),
        "pct_ts8_aligned_genes": float(100.0 * len(aligned_ensts) / len(hek_ensts)),
        "n_matched_mirna_families": int(ts_df["miRNA family"].nunique()),
        "cohorts": {},
        "webb6_wcr_gt_vs_ts8_aligned": {},
    }

    y_all = hek["log2fc"].to_numpy(dtype=np.float64)
    gt_all = hek["GeoTarget_3UTR"].to_numpy(dtype=np.float64)
    mb_all = hek["miRBind2_3UTR_V4"].to_numpy(dtype=np.float64)
    mirs_all = hek["miRNA"].astype(str).to_numpy()
    genes_all = hek["ENST"].astype(str).to_numpy()

    for cname, mask in cohorts.items():
        ts8_results["cohorts"][cname] = {
            "n_pairs": int(mask.sum()),
            "n_nonzero_ts8_sites": int((ts_w[mask] < 0).sum()),
            "TargetScan_Weighted_ContextPP": eval_reg(y_all[mask], ts_w[mask]),
            "TargetScan_Unweighted_ContextPP": eval_reg(y_all[mask], ts_u[mask]),
            "GeoTarget_3UTR_matched": eval_reg(y_all[mask], gt_all[mask]),
            "miRBind2_3UTR_V4_matched": eval_reg(y_all[mask], mb_all[mask]),
        }
        r_ts = ts8_results["cohorts"][cname]["TargetScan_Weighted_ContextPP"]["pearson_r"]
        r2_ts = ts8_results["cohorts"][cname]["TargetScan_Weighted_ContextPP"]["r2"]
        rho_ts = ts8_results["cohorts"][cname]["TargetScan_Weighted_ContextPP"]["spearman_rho"]
        r_gt = ts8_results["cohorts"][cname]["GeoTarget_3UTR_matched"]["pearson_r"]
        print(f"  [{cname}] N={int(mask.sum()):,} | TS8 Wt C++: r={r_ts:.4f}, rho={rho_ts:.4f}, R2={r2_ts:.4f} | GT matched r={r_gt:.4f}", flush=True)

        if cname != "four_axis_strict_seedless_ts_aligned":
            c_obs = _pseudo_obs_for_contrast(y_all[mask], gt_all[mask], ts_w[mask])
            wcr_out = {}
            for k in ("delta_pearson_r", "delta_spearman_rho", "delta_r2"):
                est, z = c_obs[k]
                wcr_out[k] = webb6_restricted_wcb_cgm_v3(z, mirs_all[mask], genes_all[mask], n_boot=9999, seed=42)
            ts8_results["webb6_wcr_gt_vs_ts8_aligned"][cname] = wcr_out
            print(f"    Webb-6 WCR GT vs TS8: dr={wcr_out['delta_pearson_r']['estimate']:+.4f} (p={wcr_out['delta_pearson_r']['p_webb6_wcr_cgm_v3']:.4f}), "
                  f"drho={wcr_out['delta_spearman_rho']['estimate']:+.4f} (p={wcr_out['delta_spearman_rho']['p_webb6_wcr_cgm_v3']:.4f}), "
                  f"dR2={wcr_out['delta_r2']['estimate']:+.4f} (p={wcr_out['delta_r2']['p_webb6_wcr_cgm_v3']:.4f})", flush=True)

    # 2. Scale-invariant Pearson r^2 for all scanMiR cohorts + verified R source parameterization
    print("[2/2] Computing scale-invariant Pearson r^2 for all scanMiR 1.12.0 cohorts...", flush=True)
    sm = json.loads(SM_JSON.read_text())
    sm_r2_summary = {"HeLa_McGeary2019": {}, "HEK293FT_GSE140218": {}}
    for ds_key in ("HeLa_McGeary2019", "HEK293FT_GSE140218"):
        for mode in ("scanMiR_centered_log2", "scanMiR_raw_log2"):
            sm_r2_summary[ds_key][mode] = {}
            for coh, metrics in sm[ds_key][mode].items():
                r = float(metrics["pearson_r"])
                sm_r2_summary[ds_key][mode][coh] = {
                    "pearson_r": r,
                    "pearson_r2": r * r,
                    "uncalibrated_r2": float(metrics["r2"]),
                    "spearman_rho": float(metrics["spearman_rho"]),
                    "auroc": float(metrics["auroc"]),
                }

    out = {
        "hek293ft_targetscan8_weighted_contextpp": ts8_results,
        "scanmir_scale_invariant_r2": sm_r2_summary,
        "scanmir_verified_r_source_formula": {
            "package_version": "scanMiR 1.12.0 + scanMiRData 1.12.0 (R 4.4.2)",
            "exact_expression": "repression = log2(1 + exp(b) * N_bg) - log2(1 + exp(b) * N)",
            "default_b": 0.5735,
            "exp_b": float(math.exp(0.5735)),
            "ratio_exp_b_over_b": float(math.exp(0.5735) / 0.5735),
            "note": "Verified verbatim from scanMiR:::.aggregate_miRNA: output is natively base-2 log2 with N_bg subtraction, while default b=0.5735 is passed through exp(b)=1.7745 (3.094x linear b), explaining amplitude over-dispersion and negative uncalibrated R^2.",
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
