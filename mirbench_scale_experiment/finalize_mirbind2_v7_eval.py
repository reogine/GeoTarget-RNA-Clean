#!/usr/bin/env python3
"""Finalize mirbind2_v7_retrained_eval.json from converged DDP checkpoint & cached v7 predictions."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.config import MIRBIND2_CKPT_PATH, MIRBIND2_CODE_DIR, STAGE1_DATA_DIR, STAGE1_DIR
from unified_cleanroom.eval.metrics import apply_bayes_shift, evaluate_stage1_metrics
from unified_cleanroom.eval.statistics import clustered_bootstrap_comparison, holm_bonferroni
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, NoGraphModel
from unified_cleanroom.train.trainer_stage1 import eval_flat_model
from mirbench_scale_experiment.train_mirbind2_v7 import (
    CACHE_DIR,
    CKPT_DIR,
    HEJRET_TEST_TSV,
    MANAKOV_TEST_TSV,
    MANAKOV_TRAIN_TSV,
    OUT_DIR,
    _load_mod,
    _prep_flat,
)
from mirbench_scale_experiment.train_mirbind2_v7_ddp import FastPairwiseOneHotWrapper, predict_fast


def main() -> None:
    t0 = time.monotonic()
    torch.set_num_threads(32)
    history = json.loads((OUT_DIR / "mirbind2_v7_retrained_history.json").read_text())
    z_v7 = np.load(CACHE_DIR / "mirbind2_v7_retrained_preds.npz")
    preds_v7_mb2 = {k: z_v7[k].astype(np.float64) for k in z_v7.files}

    df_s1 = pd.read_parquet(STAGE1_DIR / "stage1_predictions.parquet")
    df_man_lo = df_s1[df_s1["dataset"] == "Manakov2022_leftout"].reset_index(drop=True)
    df_klim = df_s1[df_s1["dataset"] == "Klimentova2022_test"].reset_index(drop=True)
    df_mt = pd.read_csv(MANAKOV_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"]).rename(
        columns={"gene": "target", "noncodingRNA": "miRNA"}
    )
    df_hj = pd.read_csv(HEJRET_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"]).rename(
        columns={"gene": "target", "noncodingRNA": "miRNA"}
    )
    dfs = {
        "Manakov2022_leftout": df_man_lo,
        "Klimentova2022_test": df_klim,
        "Manakov2022_test": df_mt,
        "Hejret2023_test": df_hj,
    }

    # Score official v5 miRBind2 on Manakov2022_test & Hejret2023_test (using FastWrapper, 5.96e-8 parity)
    models_mod = _load_mod("mirbind2_models_fin", MIRBIND2_CODE_DIR / "shared" / "models.py")
    off_ckpt = torch.load(MIRBIND2_CKPT_PATH, map_location="cpu", weights_only=False)
    off_base = models_mod.get_model("pairwise_onehot", **off_ckpt["model_params"])
    off_base.load_state_dict(off_ckpt["model_state_dict"])
    off_wrap = FastPairwiseOneHotWrapper(off_base)

    mt_mb2_off = predict_fast(off_wrap, df_mt["target"].astype(str).tolist(), df_mt["miRNA"].astype(str).tolist(), bs=2048)
    hj_mb2_off = predict_fast(off_wrap, df_hj["target"].astype(str).tolist(), df_hj["miRNA"].astype(str).tolist(), bs=2048)
    print(f"[Finalize] Scored official v5 miRBind2 on Manakov_test & Hejret_test in {time.monotonic()-t0:.1f}s", flush=True)

    needed = pd.read_parquet(CACHE_DIR / "needed_rows.parquet")
    tr_idx = needed[needed["split_role"] == "train"]["orig_idx"].to_numpy(dtype=np.int64)
    tr_clusts = set(
        pd.read_csv(MANAKOV_TRAIN_TSV, sep="\t", usecols=["gene_cluster_ID"]).iloc[tr_idx]["gene_cluster_ID"].astype(str).str.strip().unique()
    )

    manifest_mb = json.loads((OUT_DIR / "mirbench_split_manifest.json").read_text())
    pi_mb = float(manifest_mb["pi_train"])
    shift_mb = float(np.log(pi_mb / (1.0 - pi_mb)))
    eval_c1 = torch.load(STAGE1_DATA_DIR / "stage1_flat_cache.pt", map_location="cpu", weights_only=False)
    eval_c2 = torch.load(CACHE_DIR / "mirbench_extra2_tests_flat_cache.pt", map_location="cpu", weights_only=False)
    flats = {
        "Manakov2022_leftout": _prep_flat(eval_c1["man_flat"]),
        "Klimentova2022_test": _prep_flat(eval_c1["klim_flat"]),
        "Hejret2023_test": _prep_flat(eval_c2["hejret_test_flat"]),
    }

    avail_lupi_seeds = sorted(
        int(p.stem.split("seed")[-1])
        for p in CKPT_DIR.glob("mirbench_nograph_student_lupi_6d_seed*.pt")
        if p.stat().st_size > 1024 and p.with_suffix(".pt.done").exists()
    )
    preds_cmp: dict[str, dict[str, np.ndarray]] = {k: {} for k in dfs}
    dev_cpu = torch.device("cpu")
    for s in avail_lupi_seeds:
        m = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30)
        m.load_state_dict(torch.load(CKPT_DIR / f"mirbench_nograph_student_lupi_6d_seed{s}.pt", map_location="cpu", weights_only=True))
        for dname in ("Manakov2022_leftout", "Klimentova2022_test", "Hejret2023_test"):
            _, pr, _ = eval_flat_model(m, flats[dname], dev_cpu, "physics_6", batch_size=2048)
            preds_cmp[dname][f"MB_NoGraph_LUPI_Seed{s}_raw"] = pr
            preds_cmp[dname][f"MB_NoGraph_LUPI_Seed{s}"] = apply_bayes_shift(pr, shift_mb)
    for dname in ("Manakov2022_leftout", "Klimentova2022_test", "Hejret2023_test"):
        ens_r = np.mean([preds_cmp[dname][f"MB_NoGraph_LUPI_Seed{s}_raw"] for s in avail_lupi_seeds], axis=0)
        preds_cmp[dname]["MB_NoGraph_LUPI_Ensemble"] = apply_bayes_shift(ens_r, shift_mb)

    m_dup = DuplexOnlyModel(dropout=0.25)
    m_dup.load_state_dict(torch.load(CKPT_DIR / "duplex_only_seed42.pt", map_location="cpu", weights_only=True))
    for dname in ("Manakov2022_leftout", "Klimentova2022_test", "Hejret2023_test"):
        _, pr, _ = eval_flat_model(m_dup, flats[dname], dev_cpu, None, batch_size=2048)
        preds_cmp[dname]["MB_DuplexOnly_Seed42"] = apply_bayes_shift(pr, shift_mb)

    preds_cmp["Manakov2022_leftout"]["miRBind2_Official_v5"] = df_man_lo["prob_miRBind2"].to_numpy(dtype=np.float64)
    preds_cmp["Klimentova2022_test"]["miRBind2_Official_v5"] = df_klim["prob_miRBind2"].to_numpy(dtype=np.float64)
    preds_cmp["Manakov2022_test"]["miRBind2_Official_v5"] = mt_mb2_off
    preds_cmp["Hejret2023_test"]["miRBind2_Official_v5"] = hj_mb2_off
    for dname in dfs:
        preds_cmp[dname]["miRBind2_v7_Retrained"] = preds_v7_mb2[dname]

    out = {
        "training_history": history,
        "cohorts": {},
        "manakov_leftout_seed_strata": {},
        "paired_bootstrap_and_tost": {},
    }
    for dname, sdf in dfs.items():
        y = sdf["label"].to_numpy(dtype=int)
        out["cohorts"][dname] = {
            "n_samples": int(len(y)),
            "pi_test": float(y.mean()),
            "miRBind2_v7_Retrained": evaluate_stage1_metrics(y, preds_v7_mb2[dname], preds_v7_mb2[dname]),
            "miRBind2_Official_v5": evaluate_stage1_metrics(y, preds_cmp[dname]["miRBind2_Official_v5"], preds_cmp[dname]["miRBind2_Official_v5"]),
        }

    mt_cdisj = ~df_mt["gene_cluster_ID"].astype(str).str.strip().isin(tr_clusts).to_numpy()
    ym_c = df_mt["label"].to_numpy(dtype=int)[mt_cdisj]
    out["cohorts"]["Manakov2022_test_cluster_disjoint"] = {
        "n_samples": int(mt_cdisj.sum()),
        "pi_test": float(ym_c.mean()),
        "miRBind2_v7_Retrained": evaluate_stage1_metrics(ym_c, preds_v7_mb2["Manakov2022_test"][mt_cdisj], preds_v7_mb2["Manakov2022_test"][mt_cdisj]),
        "miRBind2_Official_v5": evaluate_stage1_metrics(ym_c, mt_mb2_off[mt_cdisj], mt_mb2_off[mt_cdisj]),
    }

    for sk in sorted(df_man_lo["seed_type"].unique()):
        sm = (df_man_lo["seed_type"] == sk).to_numpy()
        yk = df_man_lo["label"].to_numpy(dtype=int)[sm]
        out["manakov_leftout_seed_strata"][sk] = {
            "n": int(sm.sum()),
            "miRBind2_v7_Retrained_aps": float(evaluate_stage1_metrics(yk, preds_v7_mb2["Manakov2022_leftout"][sm])["aps"]),
            "miRBind2_Official_v5_aps": float(evaluate_stage1_metrics(yk, preds_cmp["Manakov2022_leftout"]["miRBind2_Official_v5"][sm])["aps"]),
        }

    comp_pairs = [
        ("MB_NoGraph_LUPI_Seed42_vs_miRBind2_v7_Retrained", "MB_NoGraph_LUPI_Seed42", "miRBind2_v7_Retrained"),
        ("MB_NoGraph_LUPI_Ensemble_vs_miRBind2_v7_Retrained", "MB_NoGraph_LUPI_Ensemble", "miRBind2_v7_Retrained"),
        ("MB_DuplexOnly_Seed42_vs_miRBind2_v7_Retrained", "MB_DuplexOnly_Seed42", "miRBind2_v7_Retrained"),
        ("miRBind2_v7_Retrained_vs_miRBind2_Official_v5", "miRBind2_v7_Retrained", "miRBind2_Official_v5"),
    ]
    for cname in ("Manakov2022_leftout", "Klimentova2022_test", "Hejret2023_test"):
        sdf = dfs[cname]
        yc = sdf["label"].to_numpy(dtype=int)
        fam = {}
        raw_p = {}
        for comp, ma, mb in comp_pairs:
            r10 = clustered_bootstrap_comparison(yc, preds_cmp[cname][ma], preds_cmp[cname][mb], sdf["miRNA"], n_bootstrap=2000, seed=42, tost_margin=0.01)
            r05 = clustered_bootstrap_comparison(yc, preds_cmp[cname][ma], preds_cmp[cname][mb], sdf["miRNA"], n_bootstrap=2000, seed=42, tost_margin=0.005)
            r10["p_tost_equiv_aps_005"] = r05["p_tost_equiv_aps"]
            fam[comp] = r10
            raw_p[comp] = r10["p_raw_aps"]
        for comp, hp in holm_bonferroni(raw_p).items():
            fam[comp]["p_holm_aps"] = hp
        out["paired_bootstrap_and_tost"][cname] = fam

    out_path = OUT_DIR / "mirbind2_v7_retrained_eval.json"
    tmp_p = out_path.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp_p.replace(out_path)

    print("\n=== MIRBIND2 v7-RETRAINED VS OFFICIAL v5 SUMMARY ===", flush=True)
    for cname in ("Manakov2022_leftout", "Manakov2022_test", "Manakov2022_test_cluster_disjoint", "Hejret2023_test", "Klimentova2022_test"):
        c = out["cohorts"][cname]
        r_v7, r_v5 = c["miRBind2_v7_Retrained"], c["miRBind2_Official_v5"]
        print(
            f"  {cname:35s} (N={c['n_samples']:>7,}) | "
            f"v7 APS={r_v7['aps']:.4f} AUC={r_v7['auroc']:.4f} ECE={r_v7['ece']:.4f} | "
            f"v5 APS={r_v5['aps']:.4f} AUC={r_v5['auroc']:.4f} ECE={r_v5['ece']:.4f}",
            flush=True,
        )
    print("\n=== BOOTSTRAP VS MB-NOGRAPH (v7-RETRAINED MIRBIND2) ===", flush=True)
    for cname in ("Manakov2022_leftout", "Klimentova2022_test", "Hejret2023_test"):
        for comp, d in out["paired_bootstrap_and_tost"][cname].items():
            print(
                f"  [{cname:20s}] {comp:50s} | dAPS={d['delta_aps_point_estimate']:+.4f} "
                f"CI=[{d['delta_aps_ci95'][0]:+.4f},{d['delta_aps_ci95'][1]:+.4f}] "
                f"p_holm={d['p_holm_aps']:.4f} TOST01={d['p_tost_equiv_aps']:.4f}",
                flush=True,
            )
    print(f"[DONE] Finalized in {time.monotonic()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
