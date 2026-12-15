#!/usr/bin/env python3
"""21-Way Sharded 4-Dataset miRBench v7 Evaluator (1 model per SLURM task, ~3 min wall-clock) + merge."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _extra_sp in (
    ROOT / "ExternalBenchmarks" / "apptainer_python_packages_prob" / "lib" / "python3.10" / "site-packages",
    ROOT / "GeoTarget-RNA-Probabilistic-Optimized" / "apptainer_packages",
):
    if str(_extra_sp) not in sys.path:
        sys.path.append(str(_extra_sp))

from sklearn.metrics import average_precision_score, roc_auc_score
from unified_cleanroom.config import STAGE1_CKPT_DIR, STAGE1_DATA_DIR, STAGE1_DIR
from unified_cleanroom.eval.metrics import apply_bayes_shift, evaluate_stage1_metrics
from unified_cleanroom.eval.statistics import clustered_bootstrap_comparison, holm_bonferroni
from unified_cleanroom.models.baselines import predict_mirbench_cnn_offline, predict_mirbind2_offline
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, NoGraphModel
from unified_cleanroom.train.trainer_stage1 import eval_flat_model
from mirbench_scale_experiment.eval_all_4_mirbench_sets import (
    CACHE_DIR, CKPT_DIR, EXP_DIR, HEJRET_TEST_TSV, MANAKOV_TEST_TSV, OUT_DIR,
    _align_deepexomir_v5_scores, _prep_flat,
)

SHARD_DIR = CACHE_DIR / "eval4_model_shards"
LUPI_SEEDS = [42, 44, 45, 46]
TEACH_SEEDS = [42, 44, 45, 46]
NAT_SEEDS = [42, 44, 45, 46]


def _model_specs() -> list[tuple[str, str, Path | None, str | None, int]]:
    # (name, kind, ckpt_path, phys_key, physics_dim)
    specs: list[tuple[str, str, Path | None, str | None, int]] = []
    for s in LUPI_SEEDS:
        specs.append((f"MB_NoGraph_LUPI_Seed{s}", "nograph", CKPT_DIR / f"mirbench_nograph_student_lupi_6d_seed{s}.pt", "physics_6", 6))
    for s in TEACH_SEEDS:
        specs.append((f"MB_NoGraph_Teacher30D_Seed{s}", "nograph", CKPT_DIR / f"mirbench_nograph_teacher_30d_seed{s}.pt", "physics_30_fixed", 30))
    for s in NAT_SEEDS:
        specs.append((f"MB_NoGraph_Native_Seed{s}", "nograph", CKPT_DIR / f"mirbench_nograph_student_native_6d_seed{s}.pt", "physics_6", 6))
    specs.append(("MB_DuplexOnly_Seed42", "duplex", CKPT_DIR / "duplex_only_seed42.pt", None, 0))
    for s in (42, 43, 44, 45, 46):
        specs.append((f"v26_NoGraph_LUPI_Seed{s}", "nograph", STAGE1_CKPT_DIR / f"nograph_student_lupi_6d_seed{s}.pt", "physics_6", 6))
    specs.append(("v26_DuplexOnly_Seed42", "duplex", STAGE1_CKPT_DIR / "duplex_only_seed42.pt", None, 0))
    specs.append(("miRBind2_extra2", "mirbind2", None, None, 0))
    specs.append(("miRBenchCNN_extra2", "mirbenchcnn", None, None, 0))
    return specs


def run_task(task_id: int) -> None:
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    specs = _model_specs()
    name, kind, ckpt_p, phys_key, pdim = specs[task_id]
    out_npz = SHARD_DIR / f"{task_id:02d}_{name}.npz"
    if out_npz.exists():
        print(f"[Shard {task_id}] {name} already exists.", flush=True)
        return

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if kind in ("nograph", "duplex"):
        c1 = torch.load(STAGE1_DATA_DIR / "stage1_flat_cache.pt", map_location="cpu", weights_only=False)
        c2 = torch.load(CACHE_DIR / "mirbench_extra2_tests_flat_cache.pt", map_location="cpu", weights_only=False)
        flats = {
            "Manakov2022_leftout": _prep_flat(c1["man_flat"]),
            "Klimentova2022_test": _prep_flat(c1["klim_flat"]),
            "Manakov2022_test": _prep_flat(c2["manakov_test_flat"]),
            "Hejret2023_test": _prep_flat(c2["hejret_test_flat"]),
        }
        m = NoGraphModel(physics_dim=pdim, dropout=0.25, aux_phys_dim=30).to(device) if kind == "nograph" else DuplexOnlyModel(dropout=0.25).to(device)
        m.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
        res = {}
        for dname, fdata in flats.items():
            _, pr, _ = eval_flat_model(m, fdata, device, phys_key, batch_size=2048)
            res[dname] = pr
        tmp = SHARD_DIR / f"{task_id:02d}_{name}.tmp.npz"
        np.savez_compressed(tmp, **res)
        tmp.replace(out_npz)
    elif kind == "mirbind2":
        df_mt = pd.read_csv(MANAKOV_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA"])
        df_hj = pd.read_csv(HEJRET_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA"])
        mt = predict_mirbind2_offline(df_mt["gene"].astype(str).tolist(), df_mt["noncodingRNA"].astype(str).tolist(), device=device, batch_size=2048)
        hj = predict_mirbind2_offline(df_hj["gene"].astype(str).tolist(), df_hj["noncodingRNA"].astype(str).tolist(), device=device, batch_size=1024)
        tmp = SHARD_DIR / f"{task_id:02d}_{name}.tmp.npz"
        np.savez_compressed(tmp, Manakov2022_test=mt, Hejret2023_test=hj)
        tmp.replace(out_npz)
    elif kind == "mirbenchcnn":
        df_mt = pd.read_csv(MANAKOV_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA"])
        df_hj = pd.read_csv(HEJRET_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA"])
        mt = predict_mirbench_cnn_offline(df_mt["gene"].astype(str).tolist(), df_mt["noncodingRNA"].astype(str).tolist(), batch_size=2048)
        hj = predict_mirbench_cnn_offline(df_hj["gene"].astype(str).tolist(), df_hj["noncodingRNA"].astype(str).tolist(), batch_size=1024)
        tmp = SHARD_DIR / f"{task_id:02d}_{name}.tmp.npz"
        np.savez_compressed(tmp, Manakov2022_test=mt, Hejret2023_test=hj)
        tmp.replace(out_npz)
    print(f"[Shard {task_id:02d}] {name} finished in {time.monotonic()-t0:.1f}s!", flush=True)


def try_merge() -> None:
    specs = _model_specs()
    paths = [SHARD_DIR / f"{i:02d}_{s[0]}.npz" for i, s in enumerate(specs)]
    if not all(p.exists() for p in paths):
        done = sum(p.exists() for p in paths)
        print(f"[MergeEval4] {done}/{len(paths)} shards ready.", flush=True)
        return
    if (OUT_DIR / "mirbench_4set_evaluation.json").exists():
        print("[MergeEval4] mirbench_4set_evaluation.json already exists.", flush=True)
        return

    t0 = time.monotonic()
    manifest_mb = json.loads((OUT_DIR / "mirbench_split_manifest.json").read_text())
    pi_mb = float(manifest_mb["pi_train"])
    shift_mb = float(np.log(pi_mb / (1.0 - pi_mb)))
    shift_v26 = float(json.loads((STAGE1_DIR / "stage1_metrics.json").read_text())["bayes_log_shift"])

    df_s1 = pd.read_parquet(STAGE1_DIR / "stage1_predictions.parquet")
    df_man_lo = df_s1[df_s1["dataset"] == "Manakov2022_leftout"].reset_index(drop=True)
    df_klim = df_s1[df_s1["dataset"] == "Klimentova2022_test"].reset_index(drop=True)
    df_mt_raw = pd.read_csv(MANAKOV_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"])
    df_mt = pd.DataFrame({
        "dataset": "Manakov2022_test", "target": df_mt_raw["gene"].astype(str),
        "miRNA": df_mt_raw["noncodingRNA"].astype(str), "label": df_mt_raw["label"].astype(int),
        "gene_cluster_ID": df_mt_raw["gene_cluster_ID"].astype(str),
    })
    df_hj_raw = pd.read_csv(HEJRET_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "label", "gene_cluster_ID"])
    df_hj = pd.DataFrame({
        "dataset": "Hejret2023_test", "target": df_hj_raw["gene"].astype(str),
        "miRNA": df_hj_raw["noncodingRNA"].astype(str), "label": df_hj_raw["label"].astype(int),
        "gene_cluster_ID": df_hj_raw["gene_cluster_ID"].astype(str),
    })
    dfs = {
        "Manakov2022_leftout": df_man_lo, "Klimentova2022_test": df_klim,
        "Manakov2022_test": df_mt, "Hejret2023_test": df_hj,
    }
    dnames = list(dfs.keys())
    preds_raw: dict[str, dict[str, np.ndarray]] = {k: {} for k in dnames}
    preds_cal: dict[str, dict[str, np.ndarray]] = {k: {} for k in dnames}

    for i, (name, kind, _, _, _) in enumerate(specs):
        z = np.load(paths[i])
        if kind in ("nograph", "duplex"):
            sh = shift_mb if name.startswith("MB_") else shift_v26
            for d in dnames:
                pr = z[d].astype(np.float64)
                preds_raw[d][name] = pr
                preds_cal[d][name] = apply_bayes_shift(pr, sh)
        elif kind == "mirbind2":
            preds_raw["Manakov2022_test"]["miRBind2"] = preds_cal["Manakov2022_test"]["miRBind2"] = z["Manakov2022_test"].astype(np.float64)
            preds_raw["Hejret2023_test"]["miRBind2"] = preds_cal["Hejret2023_test"]["miRBind2"] = z["Hejret2023_test"].astype(np.float64)
        elif kind == "mirbenchcnn":
            preds_raw["Manakov2022_test"]["miRBenchCNN"] = preds_cal["Manakov2022_test"]["miRBenchCNN"] = z["Manakov2022_test"].astype(np.float64)
            preds_raw["Hejret2023_test"]["miRBenchCNN"] = preds_cal["Hejret2023_test"]["miRBenchCNN"] = z["Hejret2023_test"].astype(np.float64)

    for cname, sdf in (("Manakov2022_leftout", df_man_lo), ("Klimentova2022_test", df_klim)):
        preds_cal[cname]["miRBind2"] = preds_raw[cname]["miRBind2"] = sdf["prob_miRBind2"].to_numpy(dtype=np.float64)
        preds_cal[cname]["miRBenchCNN"] = preds_raw[cname]["miRBenchCNN"] = sdf["prob_miRBenchCNN"].to_numpy(dtype=np.float64)
        preds_cal[cname]["DeepExoMir_v19_6chBPCNN_ZeroBackbone"] = preds_raw[cname]["DeepExoMir_v19_6chBPCNN_ZeroBackbone"] = sdf["prob_DeepExoMir_v19"].to_numpy(dtype=np.float64)

    for d in dnames:
        ens_lupi = np.mean([preds_raw[d][f"MB_NoGraph_LUPI_Seed{s}"] for s in LUPI_SEEDS], axis=0)
        preds_raw[d]["MB_NoGraph_LUPI_Ensemble"] = ens_lupi
        preds_cal[d]["MB_NoGraph_LUPI_Ensemble"] = apply_bayes_shift(ens_lupi, shift_mb)

        ens_teach = np.mean([preds_raw[d][f"MB_NoGraph_Teacher30D_Seed{s}"] for s in TEACH_SEEDS], axis=0)
        preds_raw[d]["MB_NoGraph_Teacher30D_Ensemble"] = ens_teach
        preds_cal[d]["MB_NoGraph_Teacher30D_Ensemble"] = apply_bayes_shift(ens_teach, shift_mb)

        ens_v26 = np.mean([preds_raw[d][f"v26_NoGraph_LUPI_Seed{s}"] for s in (42, 43, 44, 45, 46)], axis=0)
        preds_raw[d]["v26_NoGraph_LUPI_Ensemble"] = ens_v26
        preds_cal[d]["v26_NoGraph_LUPI_Ensemble"] = apply_bayes_shift(ens_v26, shift_v26)

    out_metrics: dict = {
        "n_lupi_seeds_evaluated": len(LUPI_SEEDS),
        "lupi_seeds": LUPI_SEEDS,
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
            out_metrics["cohorts"][dname]["models"][mname] = evaluate_stage1_metrics(y, preds_cal[dname][mname], preds_raw[dname][mname])

    tr_raw = pd.read_csv(EXP_DIR / "data" / "Manakov2022_train.tsv", sep="\t", usecols=["gene_cluster_ID"])
    needed = pd.read_parquet(CACHE_DIR / "needed_rows.parquet")
    tr_clusts = set(tr_raw["gene_cluster_ID"].iloc[needed[needed["split_role"] == "train"]["orig_idx"].to_numpy()].astype(str).str.strip().unique())
    mt_cdisj_mask = ~df_mt["gene_cluster_ID"].str.strip().isin(tr_clusts).to_numpy()
    if mt_cdisj_mask.sum() > 0:
        ym = df_mt["label"].to_numpy(dtype=int)[mt_cdisj_mask]
        out_metrics["cohorts"]["Manakov2022_test_cluster_disjoint"] = {
            "n_samples": int(mt_cdisj_mask.sum()), "pi_test": float(ym.mean()),
            "models": {m: evaluate_stage1_metrics(ym, preds_cal["Manakov2022_test"][m][mt_cdisj_mask], preds_raw["Manakov2022_test"][m][mt_cdisj_mask]) for m in preds_cal["Manakov2022_test"]},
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
            block["models"][mname] = evaluate_stage1_metrics(ym, preds_cal[dname][mname][mmask])
        for dx_name, dx_arr in dx_dict.items():
            if np.nanmin(dx_arr) >= 0.0 and np.nanmax(dx_arr) <= 1.0:
                block["models"][dx_name] = evaluate_stage1_metrics(ym, dx_arr)
            else:
                block["models"][dx_name] = {
                    "aps": float(average_precision_score(ym, dx_arr)),
                    "auroc": float(roc_auc_score(ym, dx_arr)),
                    "n_samples": int(len(ym)),
                }
        out_metrics["deepexomir_v5_matched_cohorts"][dname] = block

    for sk in sorted(df_man_lo["seed_type"].unique()):
        sm = (df_man_lo["seed_type"] == sk).to_numpy()
        yk = df_man_lo["label"].to_numpy(dtype=int)[sm]
        out_metrics["manakov_leftout_seed_strata"][sk] = {
            "n": int(sm.sum()),
            "models": {m: float(evaluate_stage1_metrics(yk, preds_cal["Manakov2022_leftout"][m][sm])["aps"]) for m in ("MB_NoGraph_LUPI_Seed42", "MB_NoGraph_LUPI_Ensemble", "MB_DuplexOnly_Seed42", "v26_NoGraph_LUPI_Ensemble", "v26_NoGraph_LUPI_Seed42", "miRBind2", "miRBenchCNN")},
        }

    pairs = [
        ("MB_NoGraph_LUPI_Seed42_vs_miRBind2", "MB_NoGraph_LUPI_Seed42", "miRBind2"),
        ("MB_NoGraph_LUPI_Ensemble_vs_miRBind2", "MB_NoGraph_LUPI_Ensemble", "miRBind2"),
        ("MB_NoGraph_LUPI_Seed42_vs_miRBenchCNN", "MB_NoGraph_LUPI_Seed42", "miRBenchCNN"),
        ("MB_NoGraph_LUPI_Seed42_vs_v26_NoGraph_Seed42", "MB_NoGraph_LUPI_Seed42", "v26_NoGraph_LUPI_Seed42"),
        ("MB_NoGraph_LUPI_Seed42_vs_MB_NoGraph_Native_Seed42", "MB_NoGraph_LUPI_Seed42", "MB_NoGraph_Native_Seed42"),
        ("MB_NoGraph_LUPI_Seed42_vs_MB_Teacher30D_Seed42", "MB_NoGraph_LUPI_Seed42", "MB_NoGraph_Teacher30D_Seed42"),
        ("MB_NoGraph_LUPI_Seed42_vs_MB_DuplexOnly_Seed42", "MB_NoGraph_LUPI_Seed42", "MB_DuplexOnly_Seed42"),
    ]
    for cname in ("Manakov2022_leftout", "Klimentova2022_test", "Hejret2023_test"):
        sdf = dfs[cname]
        yc = sdf["label"].to_numpy(dtype=int)
        fam, raw_p = {}, {}
        for comp, ma, mb in pairs:
            r10 = clustered_bootstrap_comparison(yc, preds_cal[cname][ma], preds_cal[cname][mb], sdf["miRNA"], n_bootstrap=2000, seed=42, tost_margin=0.01)
            r05 = clustered_bootstrap_comparison(yc, preds_cal[cname][ma], preds_cal[cname][mb], sdf["miRNA"], n_bootstrap=2000, seed=42, tost_margin=0.005)
            r10["p_tost_equiv_aps_005"] = r05["p_tost_equiv_aps"]
            fam[comp] = r10
            raw_p[comp] = r10["p_raw_aps"]
        for comp, hp in holm_bonferroni(raw_p).items():
            fam[comp]["p_holm_aps"] = hp
        out_metrics["paired_bootstrap_and_tost"][cname] = fam

    tmp = OUT_DIR / "mirbench_4set_evaluation.json.tmp"
    tmp.write_text(json.dumps(out_metrics, indent=2), encoding="utf-8")
    tmp.replace(OUT_DIR / "mirbench_4set_evaluation.json")
    print(f"[MergeEval4] Saved mirbench_4set_evaluation.json in {time.monotonic()-t0:.1f}s!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    args = ap.parse_args()
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "10"))
    torch.set_num_threads(threads)
    if args.task == "merge":
        try_merge()
    else:
        run_task(int(args.task))
        try_merge()


if __name__ == "__main__":
    main()
