#!/usr/bin/env python3
"""Comprehensive 4-Dataset miRBench v7 Evaluation & Fair Baseline Audit across:
1. AGO2_eCLIP_Manakov2022_leftout (N=20,054)
2. AGO2_eCLIP_Manakov2022_test    (N=324,171; plus cluster-disjoint subset)
3. AGO2_CLASH_Hejret2023_test     (N=1,018)
4. AGO2_eCLIP_Klimentova2022_test (N=954)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _extra_sp in (
    ROOT / "ExternalBenchmarks" / "apptainer_python_packages_prob" / "lib" / "python3.10" / "site-packages",
    ROOT / "GeoTarget-RNA-Probabilistic-Optimized" / "apptainer_packages",
):
    if str(_extra_sp) not in sys.path:
        sys.path.append(str(_extra_sp))

from unified_cleanroom.config import STAGE1_CKPT_DIR, STAGE1_DATA_DIR, STAGE1_DIR
from unified_cleanroom.data.features import normalize_rna
from unified_cleanroom.eval.metrics import apply_bayes_shift, evaluate_stage1_metrics
from unified_cleanroom.eval.statistics import clustered_bootstrap_comparison, holm_bonferroni
from unified_cleanroom.models.baselines import predict_mirbench_cnn_offline, predict_mirbind2_offline
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, NoGraphModel
from unified_cleanroom.train.trainer_stage1 import eval_flat_model

EXP_DIR = ROOT / "mirbench_scale_experiment"
CACHE_DIR = EXP_DIR / "cache"
CKPT_DIR = EXP_DIR / "outputs" / "checkpoints"
OUT_DIR = EXP_DIR / "outputs"
DX_SCORES_DIR = ROOT / "Experimentation_Distillation" / "models" / "DeepExoMir" / "manuscript" / "BiB_submission" / "baseline_scores"

MANAKOV_TEST_TSV = Path("~/.miRBench/datasets/20540907/AGO2_eCLIP_Manakov2022/test/dataset.tsv")
HEJRET_TEST_TSV = Path("~/.miRBench/datasets/20540907/AGO2_CLASH_Hejret2023/test/dataset.tsv")


def _prep_flat(d: dict) -> dict:
    out = dict(d)
    out["t_tok"] = out["t_tok"].to(torch.long)
    out["m_tok"] = out["m_tok"].to(torch.long)
    out["stem_mask"] = out["stem_mask"].to(torch.float32)
    out["physics_6"] = out["physics_6"].to(torch.float32)
    out["physics_30_fixed"] = out["physics_30_fixed"].to(torch.float32)
    out["y"] = out["y"].to(torch.float32)
    return out


def _align_deepexomir_v5_scores(v7_df: pd.DataFrame, prefix: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    v5_df = pd.read_csv(DX_SCORES_DIR / f"{prefix}_dataframe.tsv", sep="\t", usecols=["gene", "noncodingRNA", "label"])
    v5_keys = list(zip(v5_df["gene"].map(normalize_rna), v5_df["noncodingRNA"].map(normalize_rna), v5_df["label"].astype(int)))
    key_to_idx = {k: idx for idx, k in enumerate(v5_keys)}

    v7_keys = list(zip(v7_df["target"].map(normalize_rna), v7_df["miRNA"].map(normalize_rna), v7_df["label"].astype(int)))
    matched_mask = np.array([k in key_to_idx for k in v7_keys], dtype=bool)
    matched_idx = np.array([key_to_idx[k] for k in v7_keys if k in key_to_idx], dtype=np.int64)

    score_files = {
        "DeepExoMir_v19_Full": f"{prefix}_DeepExoMir_v19.npy",
        "DeepExoMir_Lite_noStructure": f"{prefix}_v19_noStructure.npy",
        "DeepExoMir_noRNALM": f"{prefix}_v19_noRNALM.npy",
        "InteractionAwareModel_Yang2024": f"{prefix}_InteractionAwareModel_Yang2024.npy",
        "TargetNet_Min2021": f"{prefix}_TargetNet_Min2021.npy",
        "TargetScanCNN_McGeary2019": f"{prefix}_TargetScanCnn_McGeary2019.npy",
    }
    aligned = {}
    for name, fname in score_files.items():
        p = DX_SCORES_DIR / fname
        if p.exists():
            arr = np.load(p).astype(np.float64).reshape(-1)
            aligned[name] = arr[matched_idx]
    return matched_mask, aligned


def main() -> None:
    t0 = time.monotonic()
    torch.set_num_threads(max(1, min(48, os.cpu_count() or 16)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Eval4Sets] Device={device} (threads={torch.get_num_threads()})", flush=True)

    manifest_mb = json.loads((OUT_DIR / "mirbench_split_manifest.json").read_text())
    pi_mb = float(manifest_mb["pi_train"])
    shift_mb = float(np.log(pi_mb / (1.0 - pi_mb)))

    s1_metrics = json.loads((STAGE1_DIR / "stage1_metrics.json").read_text())
    shift_v26 = float(s1_metrics["bayes_log_shift"])

    eval_c1 = torch.load(STAGE1_DATA_DIR / "stage1_flat_cache.pt", map_location="cpu", weights_only=False)
    eval_c2 = torch.load(CACHE_DIR / "mirbench_extra2_tests_flat_cache.pt", map_location="cpu", weights_only=False)
    flats = {
        "Manakov2022_leftout": _prep_flat(eval_c1["man_flat"]),
        "Klimentova2022_test": _prep_flat(eval_c1["klim_flat"]),
        "Manakov2022_test": _prep_flat(eval_c2["manakov_test_flat"]),
        "Hejret2023_test": _prep_flat(eval_c2["hejret_test_flat"]),
    }

    df_s1 = pd.read_parquet(STAGE1_DIR / "stage1_predictions.parquet")
    df_man_lo = df_s1[df_s1["dataset"] == "Manakov2022_leftout"].reset_index(drop=True)
    df_klim = df_s1[df_s1["dataset"] == "Klimentova2022_test"].reset_index(drop=True)

    df_mt_raw = pd.read_csv(MANAKOV_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"])
    df_mt = pd.DataFrame({
        "dataset": "Manakov2022_test",
        "target": df_mt_raw["gene"].astype(str),
        "miRNA": df_mt_raw["noncodingRNA"].astype(str),
        "label": df_mt_raw["label"].astype(int),
        "gene_cluster_ID": df_mt_raw["gene_cluster_ID"].astype(str),
    })
    df_hj_raw = pd.read_csv(HEJRET_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"])
    df_hj = pd.DataFrame({
        "dataset": "Hejret2023_test",
        "target": df_hj_raw["gene"].astype(str),
        "miRNA": df_hj_raw["noncodingRNA"].astype(str),
        "label": df_hj_raw["label"].astype(int),
        "gene_cluster_ID": df_hj_raw["gene_cluster_ID"].astype(str),
    })
    dfs = {
        "Manakov2022_leftout": df_man_lo,
        "Klimentova2022_test": df_klim,
        "Manakov2022_test": df_mt,
        "Hejret2023_test": df_hj,
    }

    avail_lupi_seeds = sorted(
        int(p.stem.split("seed")[-1])
        for p in CKPT_DIR.glob("mirbench_nograph_student_lupi_6d_seed*.pt")
        if p.stat().st_size > 1024 and p.with_suffix(".pt.done").exists()
    )
    avail_teach_seeds = sorted(
        int(p.stem.split("seed")[-1])
        for p in CKPT_DIR.glob("mirbench_nograph_teacher_30d_seed*.pt")
        if p.stat().st_size > 1024 and p.with_suffix(".pt.done").exists()
    )
    avail_nat_seeds = sorted(
        int(p.stem.split("seed")[-1])
        for p in CKPT_DIR.glob("mirbench_nograph_student_native_6d_seed*.pt")
        if p.stat().st_size > 1024
    )
    has_mb_dup42 = (CKPT_DIR / "duplex_only_seed42.pt").exists() and (CKPT_DIR / "duplex_only_seed42.pt").stat().st_size > 1024
    print(f"[Eval4Sets] Completed MB seeds: LUPI={avail_lupi_seeds}, Teach={avail_teach_seeds}, Nat={avail_nat_seeds}, Duplex42={has_mb_dup42}", flush=True)

    preds_cal: dict[str, dict[str, np.ndarray]] = {k: {} for k in flats}
    preds_raw: dict[str, dict[str, np.ndarray]] = {k: {} for k in flats}

    def _run_model_all4(m: nn.Module, phys_key: str | None, name: str, shift: float) -> None:
        for dname, fdata in flats.items():
            _, pr, _ = eval_flat_model(m, fdata, device, phys_key, batch_size=2048)
            preds_raw[dname][name] = pr
            preds_cal[dname][name] = apply_bayes_shift(pr, shift)

    for s in avail_lupi_seeds:
        m = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device)
        m.load_state_dict(torch.load(CKPT_DIR / f"mirbench_nograph_student_lupi_6d_seed{s}.pt", map_location=device, weights_only=True))
        _run_model_all4(m, "physics_6", f"MB_NoGraph_LUPI_Seed{s}", shift_mb)
    if avail_lupi_seeds:
        for dname in flats:
            ens_r = np.mean([preds_raw[dname][f"MB_NoGraph_LUPI_Seed{s}"] for s in avail_lupi_seeds], axis=0)
            preds_raw[dname]["MB_NoGraph_LUPI_Ensemble"] = ens_r
            preds_cal[dname]["MB_NoGraph_LUPI_Ensemble"] = apply_bayes_shift(ens_r, shift_mb)

    for s in avail_teach_seeds:
        m = NoGraphModel(physics_dim=30, dropout=0.25, aux_phys_dim=30).to(device)
        m.load_state_dict(torch.load(CKPT_DIR / f"mirbench_nograph_teacher_30d_seed{s}.pt", map_location=device, weights_only=True))
        _run_model_all4(m, "physics_30_fixed", f"MB_NoGraph_Teacher30D_Seed{s}", shift_mb)
    if avail_teach_seeds:
        for dname in flats:
            ens_t = np.mean([preds_raw[dname][f"MB_NoGraph_Teacher30D_Seed{s}"] for s in avail_teach_seeds], axis=0)
            preds_raw[dname]["MB_NoGraph_Teacher30D_Ensemble"] = ens_t
            preds_cal[dname]["MB_NoGraph_Teacher30D_Ensemble"] = apply_bayes_shift(ens_t, shift_mb)

    for s in avail_nat_seeds:
        m = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device)
        m.load_state_dict(torch.load(CKPT_DIR / f"mirbench_nograph_student_native_6d_seed{s}.pt", map_location=device, weights_only=True))
        _run_model_all4(m, "physics_6", f"MB_NoGraph_Native_Seed{s}", shift_mb)

    if has_mb_dup42:
        m = DuplexOnlyModel(dropout=0.25).to(device)
        m.load_state_dict(torch.load(CKPT_DIR / "duplex_only_seed42.pt", map_location=device, weights_only=True))
        _run_model_all4(m, None, "MB_DuplexOnly_Seed42", shift_mb)

    for s in (42, 43, 44, 45, 46):
        m = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device)
        m.load_state_dict(torch.load(STAGE1_CKPT_DIR / f"nograph_student_lupi_6d_seed{s}.pt", map_location=device, weights_only=True))
        _run_model_all4(m, "physics_6", f"v26_NoGraph_LUPI_Seed{s}", shift_v26)
    for dname in flats:
        ens_v26 = np.mean([preds_raw[dname][f"v26_NoGraph_LUPI_Seed{s}"] for s in (42, 43, 44, 45, 46)], axis=0)
        preds_raw[dname]["v26_NoGraph_LUPI_Ensemble"] = ens_v26
        preds_cal[dname]["v26_NoGraph_LUPI_Ensemble"] = apply_bayes_shift(ens_v26, shift_v26)

    m_dp_v26 = DuplexOnlyModel(dropout=0.25).to(device)
    m_dp_v26.load_state_dict(torch.load(STAGE1_CKPT_DIR / "duplex_only_seed42.pt", map_location=device, weights_only=True))
    _run_model_all4(m_dp_v26, None, "v26_DuplexOnly_Seed42", shift_v26)

    b_cache_path = CACHE_DIR / "extra2_baselines_preds.npz"
    if b_cache_path.exists():
        bz = np.load(b_cache_path)
        mt_mb2, mt_cnn, hj_mb2, hj_cnn = bz["mt_mb2"], bz["mt_cnn"], bz["hj_mb2"], bz["hj_cnn"]
    else:
        print("[Eval4Sets] Running official miRBind2 & miRBenchCNN on Manakov2022_test & Hejret2023_test...", flush=True)
        mt_mb2 = predict_mirbind2_offline(df_mt["target"].tolist(), df_mt["miRNA"].tolist(), device=device, batch_size=2048)
        hj_mb2 = predict_mirbind2_offline(df_hj["target"].tolist(), df_hj["miRNA"].tolist(), device=device, batch_size=1024)
        mt_cnn = predict_mirbench_cnn_offline(df_mt["target"].tolist(), df_mt["miRNA"].tolist(), batch_size=2048)
        hj_cnn = predict_mirbench_cnn_offline(df_hj["target"].tolist(), df_hj["miRNA"].tolist(), batch_size=1024)
        np.savez_compressed(b_cache_path, mt_mb2=mt_mb2, mt_cnn=mt_cnn, hj_mb2=hj_mb2, hj_cnn=hj_cnn)

    for cname, sdf in (("Manakov2022_leftout", df_man_lo), ("Klimentova2022_test", df_klim)):
        preds_cal[cname]["miRBind2"] = preds_raw[cname]["miRBind2"] = sdf["prob_miRBind2"].to_numpy(dtype=np.float64)
        preds_cal[cname]["miRBenchCNN"] = preds_raw[cname]["miRBenchCNN"] = sdf["prob_miRBenchCNN"].to_numpy(dtype=np.float64)
        preds_cal[cname]["DeepExoMir_v19_6chBPCNN_ZeroBackbone"] = preds_raw[cname]["DeepExoMir_v19_6chBPCNN_ZeroBackbone"] = sdf["prob_DeepExoMir_v19"].to_numpy(dtype=np.float64)

    preds_cal["Manakov2022_test"]["miRBind2"] = preds_raw["Manakov2022_test"]["miRBind2"] = mt_mb2
    preds_cal["Manakov2022_test"]["miRBenchCNN"] = preds_raw["Manakov2022_test"]["miRBenchCNN"] = mt_cnn
    preds_cal["Hejret2023_test"]["miRBind2"] = preds_raw["Hejret2023_test"]["miRBind2"] = hj_mb2
    preds_cal["Hejret2023_test"]["miRBenchCNN"] = preds_raw["Hejret2023_test"]["miRBenchCNN"] = hj_cnn

    out_metrics: dict = {
        "n_lupi_seeds_evaluated": len(avail_lupi_seeds),
        "lupi_seeds": avail_lupi_seeds,
        "pi_mirbench_train": pi_mb,
        "bayes_shift_mirbench": shift_mb,
        "cohorts": {},
        "deepexomir_v5_matched_cohorts": {},
        "manakov_leftout_seed_strata": {},
        "paired_bootstrap_and_tost": {},
    }

    for dname, sdf in dfs.items():
        y = sdf["label"].to_numpy(dtype=int)
        out_metrics["cohorts"][dname] = {"n_samples": int(len(y)), "pi_test": float(y.mean()), "models": {}}
        for mname in preds_cal[dname]:
            out_metrics["cohorts"][dname]["models"][mname] = evaluate_stage1_metrics(
                y, preds_cal[dname][mname], preds_raw[dname][mname]
            )

    tr_raw = pd.read_csv(EXP_DIR / "data" / "Manakov2022_train.tsv", sep="\t", usecols=["gene_cluster_ID"])
    needed = pd.read_parquet(CACHE_DIR / "needed_rows.parquet")
    tr_orig_idx = needed[needed["split_role"] == "train"]["orig_idx"].to_numpy()
    tr_clusts = set(tr_raw["gene_cluster_ID"].iloc[tr_orig_idx].astype(str).str.strip().unique())
    mt_cdisj_mask = ~df_mt["gene_cluster_ID"].str.strip().isin(tr_clusts).to_numpy()
    if mt_cdisj_mask.sum() > 0:
        ym = df_mt["label"].to_numpy(dtype=int)[mt_cdisj_mask]
        out_metrics["cohorts"]["Manakov2022_test_cluster_disjoint"] = {
            "n_samples": int(mt_cdisj_mask.sum()),
            "pi_test": float(ym.mean()),
            "models": {
                mname: evaluate_stage1_metrics(ym, preds_cal["Manakov2022_test"][mname][mt_cdisj_mask], preds_raw["Manakov2022_test"][mname][mt_cdisj_mask])
                for mname in preds_cal["Manakov2022_test"]
            },
        }

    for dname, prefix in (
        ("Klimentova2022_test", "AGO2_eCLIP_Klimentova2022_test"),
        ("Hejret2023_test", "AGO2_CLASH_Hejret2023_test"),
        ("Manakov2022_test", "AGO2_eCLIP_Manakov2022_test"),
    ):
        mmask, dx_dict = _align_deepexomir_v5_scores(dfs[dname], prefix)
        ym = dfs[dname]["label"].to_numpy(dtype=int)[mmask]
        block = {"n_matched": int(mmask.sum()), "n_v7_total": int(len(dfs[dname])), "models": {}}
        for mname in ("MB_NoGraph_LUPI_Seed42", "MB_NoGraph_LUPI_Ensemble", "MB_DuplexOnly_Seed42", "v26_NoGraph_LUPI_Ensemble", "v26_NoGraph_LUPI_Seed42", "miRBind2", "miRBenchCNN"):
            if mname in preds_cal[dname]:
                block["models"][mname] = evaluate_stage1_metrics(ym, preds_cal[dname][mname][mmask])
        for dx_name, dx_arr in dx_dict.items():
            block["models"][dx_name] = evaluate_stage1_metrics(ym, dx_arr)
        out_metrics["deepexomir_v5_matched_cohorts"][dname] = block

    for sk in sorted(df_man_lo["seed_type"].unique()):
        sm = (df_man_lo["seed_type"] == sk).to_numpy()
        yk = df_man_lo["label"].to_numpy(dtype=int)[sm]
        out_metrics["manakov_leftout_seed_strata"][sk] = {
            "n": int(sm.sum()),
            "models": {
                mname: float(evaluate_stage1_metrics(yk, preds_cal["Manakov2022_leftout"][mname][sm])["aps"])
                for mname in ("MB_NoGraph_LUPI_Seed42", "MB_NoGraph_LUPI_Ensemble", "MB_DuplexOnly_Seed42", "v26_NoGraph_LUPI_Ensemble", "v26_NoGraph_LUPI_Seed42", "miRBind2", "miRBenchCNN")
                if mname in preds_cal["Manakov2022_leftout"]
            },
        }

    pairs = [
        ("MB_NoGraph_LUPI_Seed42_vs_miRBind2", "MB_NoGraph_LUPI_Seed42", "miRBind2"),
        ("MB_NoGraph_LUPI_Ensemble_vs_miRBind2", "MB_NoGraph_LUPI_Ensemble", "miRBind2"),
        ("MB_NoGraph_LUPI_Seed42_vs_miRBenchCNN", "MB_NoGraph_LUPI_Seed42", "miRBenchCNN"),
        ("MB_NoGraph_LUPI_Seed42_vs_v26_NoGraph_Seed42", "MB_NoGraph_LUPI_Seed42", "v26_NoGraph_LUPI_Seed42"),
    ]
    if "MB_NoGraph_Native_Seed42" in preds_cal["Manakov2022_leftout"]:
        pairs.append(("MB_NoGraph_LUPI_Seed42_vs_MB_NoGraph_Native_Seed42", "MB_NoGraph_LUPI_Seed42", "MB_NoGraph_Native_Seed42"))
    if "MB_NoGraph_Teacher30D_Seed42" in preds_cal["Manakov2022_leftout"]:
        pairs.append(("MB_NoGraph_LUPI_Seed42_vs_MB_Teacher30D_Seed42", "MB_NoGraph_LUPI_Seed42", "MB_NoGraph_Teacher30D_Seed42"))
    if "MB_DuplexOnly_Seed42" in preds_cal["Manakov2022_leftout"]:
        pairs.append(("MB_NoGraph_LUPI_Seed42_vs_MB_DuplexOnly_Seed42", "MB_NoGraph_LUPI_Seed42", "MB_DuplexOnly_Seed42"))

    for cname in ("Manakov2022_leftout", "Klimentova2022_test", "Hejret2023_test"):
        sdf = dfs[cname]
        yc = sdf["label"].to_numpy(dtype=int)
        fam = {}
        raw_p = {}
        for comp, ma, mb in pairs:
            if ma in preds_cal[cname] and mb in preds_cal[cname]:
                r10 = clustered_bootstrap_comparison(yc, preds_cal[cname][ma], preds_cal[cname][mb], sdf["miRNA"], n_bootstrap=2000, seed=42, tost_margin=0.01)
                r05 = clustered_bootstrap_comparison(yc, preds_cal[cname][ma], preds_cal[cname][mb], sdf["miRNA"], n_bootstrap=2000, seed=42, tost_margin=0.005)
                r10["p_tost_equiv_aps_005"] = r05["p_tost_equiv_aps"]
                fam[comp] = r10
                raw_p[comp] = r10["p_raw_aps"]
        holm_p = holm_bonferroni(raw_p)
        for comp, hp in holm_p.items():
            fam[comp]["p_holm_aps"] = hp
        out_metrics["paired_bootstrap_and_tost"][cname] = fam

    tmp_p = OUT_DIR / "mirbench_4set_evaluation.json.tmp"
    tmp_p.write_text(json.dumps(out_metrics, indent=2), encoding="utf-8")
    tmp_p.replace(OUT_DIR / "mirbench_4set_evaluation.json")

    print("\n=== ALL 4 MIRBENCH v7 TEST SETS SUMMARY ===", flush=True)
    for cname in ("Manakov2022_leftout", "Manakov2022_test", "Hejret2023_test", "Klimentova2022_test"):
        print(f"\n[{cname}] (N={out_metrics['cohorts'][cname]['n_samples']:,})", flush=True)
        for m in ("MB_NoGraph_LUPI_Ensemble", "MB_NoGraph_LUPI_Seed42", "MB_DuplexOnly_Seed42", "v26_NoGraph_LUPI_Ensemble", "miRBind2", "miRBenchCNN"):
            if m in out_metrics["cohorts"][cname]["models"]:
                d = out_metrics["cohorts"][cname]["models"][m]
                print(f"  {m:30s} | APS={d['aps']:.4f}  AUROC={d['auroc']:.4f}  Brier={d['brier']:.4f}  ECE={d['ece']:.4f}", flush=True)
    print(f"\n[DONE] 4-set evaluation finished in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
