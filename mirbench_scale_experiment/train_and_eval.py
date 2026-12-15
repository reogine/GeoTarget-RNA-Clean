#!/usr/bin/env python3
"""Train GeoTarget-RNA-NoGraph (5 seeds: Teacher 30D, LUPI 6D, Native 6D) + DuplexOnly
on the full debiased miRBench Manakov2022 2D block-disjoint split and evaluate head-to-head
against miRBind2, miRBenchCNN, Physics6D, and v26-trained GeoTarget-RNA-NoGraph on
Manakov2022_leftout (N=20,054) and cross-laboratory Klimentova2022_test (N=954).
"""
from __future__ import annotations

import argparse
import json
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

from unified_cleanroom.config import STAGE1_DATA_DIR, STAGE1_DIR, compute_bayes_params
from unified_cleanroom.data.features import normalize_rna
from unified_cleanroom.eval.metrics import apply_bayes_shift, evaluate_stage1_metrics
from unified_cleanroom.eval.statistics import clustered_bootstrap_comparison, holm_bonferroni
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, NoGraphModel
from unified_cleanroom.train.trainer_stage1 import (
    eval_flat_model,
    sha256_file,
    train_duplex_only_seed,
    train_nograph_seed,
)

EXP_DIR = ROOT / "mirbench_scale_experiment"
CACHE_PATH = EXP_DIR / "cache" / "mirbench_full_flat_cache.pt"
OUT_DIR = EXP_DIR / "outputs"
CKPT_DIR = OUT_DIR / "checkpoints"


def _prep_flat(d: dict) -> dict:
    out = dict(d)
    out["t_tok"] = out["t_tok"].to(torch.long)
    out["m_tok"] = out["m_tok"].to(torch.long)
    out["stem_mask"] = out["stem_mask"].to(torch.float32)
    out["physics_6"] = out["physics_6"].to(torch.float32)
    out["physics_30_fixed"] = out["physics_30_fixed"].to(torch.float32)
    out["y"] = out["y"].to(torch.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TrainEval] Device={device} | Loading {CACHE_PATH}...", flush=True)

    full_cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    tr_flat = _prep_flat(full_cache["tr_flat"])
    val_flat = _prep_flat(full_cache["val_disj_flat"])

    eval_cache = torch.load(STAGE1_DATA_DIR / "stage1_flat_cache.pt", map_location="cpu", weights_only=False)
    man_flat = _prep_flat(eval_cache["man_flat"])
    klim_flat = _prep_flat(eval_cache["klim_flat"])

    mean_30 = tr_flat["physics_30_fixed"].mean(dim=0)
    std_30 = tr_flat["physics_30_fixed"].std(dim=0).clamp(min=1e-6)
    mean_6 = tr_flat["physics_6"].mean(dim=0)
    std_6 = tr_flat["physics_6"].std(dim=0).clamp(min=1e-6)

    pi_train, bayes_shift = compute_bayes_params(tr_flat["y"].numpy(), pi_test=0.5)
    print(
        f"[TrainEval] n_train={tr_flat['y'].shape[0]:,} (pi={pi_train:.6f}, bayes_shift={bayes_shift:+.6f}) | "
        f"n_val_disj={val_flat['y'].shape[0]:,}",
        flush=True,
    )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        for s in args.seeds:
            req_s = [
                CKPT_DIR / f"mirbench_nograph_teacher_30d_seed{s}.pt",
                CKPT_DIR / f"mirbench_nograph_student_lupi_6d_seed{s}.pt",
                CKPT_DIR / f"mirbench_nograph_student_native_6d_seed{s}.pt",
            ]
            if all(p.exists() and p.stat().st_size > 1024 for p in req_s):
                print(f"[TrainEval] Seed {s} checkpoints already exist; skipping retrain.", flush=True)
                continue
            train_nograph_seed(
                seed=s,
                tr_flat=tr_flat,
                val_flat=val_flat,
                mean_30=mean_30,
                std_30=std_30,
                mean_6=mean_6,
                std_6=std_6,
                ckpt_dir=CKPT_DIR,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                physics30_key="physics_30_fixed",
                prefix="mirbench_nograph",
                train_students=True,
            )
        train_duplex_only_seed(
            seed=args.seeds[0],
            tr_flat=tr_flat,
            val_flat=val_flat,
            ckpt_dir=CKPT_DIR,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )

    del tr_flat, full_cache
    if device.type == "cuda":
        torch.cuda.empty_cache()

    df_ref = pd.read_parquet(STAGE1_DIR / "stage1_predictions.parquet")
    df_man = df_ref[df_ref["dataset"] == "Manakov2022_leftout"].reset_index(drop=True)
    df_klim = df_ref[df_ref["dataset"] == "Klimentova2022_test"].reset_index(drop=True)

    needed_df = pd.read_parquet(EXP_DIR / "cache" / "needed_rows.parquet")
    tr_targets = set(needed_df[needed_df["split_role"] == "train"]["gene"].map(normalize_rna).unique())
    man_disj_mask = ~df_man["target"].map(normalize_rna).isin(tr_targets).to_numpy()
    klim_disj_mask = ~df_klim["target"].map(normalize_rna).isin(tr_targets).to_numpy()

    raw_preds: dict[str, dict[str, np.ndarray]] = {"Manakov2022_leftout": {}, "Klimentova2022_test": {}}
    cal_preds: dict[str, dict[str, np.ndarray]] = {"Manakov2022_leftout": {}, "Klimentova2022_test": {}}

    def _eval_both(model: nn.Module, phys_key: str | None, name: str) -> None:
        for cname, fdata in (("Manakov2022_leftout", man_flat), ("Klimentova2022_test", klim_flat)):
            _, p_raw, _ = eval_flat_model(model, fdata, device, phys_key, batch_size=1024)
            raw_preds[cname][name] = p_raw
            cal_preds[cname][name] = apply_bayes_shift(p_raw, bayes_shift)

    for s in args.seeds:
        m_t = NoGraphModel(physics_dim=30, dropout=0.25, aux_phys_dim=30).to(device)
        m_t.load_state_dict(torch.load(CKPT_DIR / f"mirbench_nograph_teacher_30d_seed{s}.pt", map_location=device, weights_only=True))
        _eval_both(m_t, "physics_30_fixed", f"MB_NoGraph_Teacher30D_Seed{s}")

        m_l = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device)
        m_l.load_state_dict(torch.load(CKPT_DIR / f"mirbench_nograph_student_lupi_6d_seed{s}.pt", map_location=device, weights_only=True))
        _eval_both(m_l, "physics_6", f"MB_NoGraph_LUPI_Seed{s}")

        m_n = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).to(device)
        m_n.load_state_dict(torch.load(CKPT_DIR / f"mirbench_nograph_student_native_6d_seed{s}.pt", map_location=device, weights_only=True))
        _eval_both(m_n, "physics_6", f"MB_NoGraph_Native_Seed{s}")

    m_dup = DuplexOnlyModel(dropout=0.25).to(device)
    m_dup.load_state_dict(torch.load(CKPT_DIR / f"duplex_only_seed{args.seeds[0]}.pt", map_location=device, weights_only=True))
    _eval_both(m_dup, None, "MB_DuplexOnly_Seed42")

    for cname in ("Manakov2022_leftout", "Klimentova2022_test"):
        raw_l_ens = np.mean([raw_preds[cname][f"MB_NoGraph_LUPI_Seed{s}"] for s in args.seeds], axis=0)
        raw_preds[cname]["MB_NoGraph_LUPI_Ensemble"] = raw_l_ens
        cal_preds[cname]["MB_NoGraph_LUPI_Ensemble"] = apply_bayes_shift(raw_l_ens, bayes_shift)

        raw_n_ens = np.mean([raw_preds[cname][f"MB_NoGraph_Native_Seed{s}"] for s in args.seeds], axis=0)
        raw_preds[cname]["MB_NoGraph_Native_Ensemble"] = raw_n_ens
        cal_preds[cname]["MB_NoGraph_Native_Ensemble"] = apply_bayes_shift(raw_n_ens, bayes_shift)

        raw_t_ens = np.mean([raw_preds[cname][f"MB_NoGraph_Teacher30D_Seed{s}"] for s in args.seeds], axis=0)
        raw_preds[cname]["MB_NoGraph_Teacher30D_Ensemble"] = raw_t_ens
        cal_preds[cname]["MB_NoGraph_Teacher30D_Ensemble"] = apply_bayes_shift(raw_t_ens, bayes_shift)

        sub_df = df_man if cname == "Manakov2022_leftout" else df_klim
        for ref_m in ("NoGraph_Ensemble", "NoGraph_Seed42", "miRBind2", "miRBenchCNN", "Physics6D", "DeepExoMir_v19"):
            col = f"prob_{ref_m}"
            rcol = f"raw_prob_{ref_m}"
            cal_preds[cname][ref_m] = sub_df[col].to_numpy(dtype=np.float64)
            raw_preds[cname][ref_m] = sub_df[rcol].to_numpy(dtype=np.float64) if rcol in sub_df.columns else cal_preds[cname][ref_m]

    metrics_out: dict = {
        "pi_train": pi_train,
        "bayes_log_shift": bayes_shift,
        "seeds": args.seeds,
        "manakov_n_target_disjoint_vs_mirbench_train": int(man_disj_mask.sum()),
        "klimentova_n_target_disjoint_vs_mirbench_train": int(klim_disj_mask.sum()),
        "cohorts": {
            "Manakov2022_leftout": {},
            "Manakov2022_leftout_target_disjoint": {},
            "Klimentova2022_test": {},
            "Klimentova2022_test_target_disjoint": {},
        },
    }
    for cname, sub_df, dmask in (
        ("Manakov2022_leftout", df_man, man_disj_mask),
        ("Klimentova2022_test", df_klim, klim_disj_mask),
    ):
        y_all = sub_df["label"].to_numpy(dtype=int)
        for mname in cal_preds[cname]:
            metrics_out["cohorts"][cname][mname] = evaluate_stage1_metrics(
                y_all, cal_preds[cname][mname], raw_preds[cname][mname]
            )
            metrics_out["cohorts"][f"{cname}_target_disjoint"][mname] = evaluate_stage1_metrics(
                y_all[dmask], cal_preds[cname][mname][dmask], raw_preds[cname][mname][dmask]
            )

    strata_out: dict = {}
    for sk in sorted(df_man["seed_type"].unique()):
        sm = (df_man["seed_type"] == sk).to_numpy()
        yk = df_man["label"].to_numpy(dtype=int)[sm]
        strata_out[sk] = {
            "n_samples": int(sm.sum()),
            "models": {
                mname: {"aps": float(evaluate_stage1_metrics(yk, cal_preds["Manakov2022_leftout"][mname][sm])["aps"])}
                for mname in ("MB_NoGraph_LUPI_Ensemble", "MB_NoGraph_LUPI_Seed42", "MB_DuplexOnly_Seed42", "NoGraph_Ensemble", "miRBind2", "miRBenchCNN")
            },
        }
    metrics_out["manakov_seed_strata"] = strata_out

    boot_out: dict = {"Manakov2022_leftout_mirna_clustered": {}, "Klimentova2022_test_mirna_clustered": {}}
    pairs_to_test = [
        ("MB_NoGraph_LUPI_Ensemble_vs_miRBind2", "MB_NoGraph_LUPI_Ensemble", "miRBind2"),
        ("MB_NoGraph_LUPI_Seed42_vs_miRBind2", "MB_NoGraph_LUPI_Seed42", "miRBind2"),
        ("MB_NoGraph_LUPI_Ensemble_vs_miRBenchCNN", "MB_NoGraph_LUPI_Ensemble", "miRBenchCNN"),
        ("MB_NoGraph_LUPI_Ensemble_vs_v26_NoGraph_Ensemble", "MB_NoGraph_LUPI_Ensemble", "NoGraph_Ensemble"),
        ("MB_NoGraph_LUPI_Seed42_vs_MB_NoGraph_Native_Seed42", "MB_NoGraph_LUPI_Seed42", "MB_NoGraph_Native_Seed42"),
        ("MB_NoGraph_LUPI_Seed42_vs_MB_DuplexOnly_Seed42", "MB_NoGraph_LUPI_Seed42", "MB_DuplexOnly_Seed42"),
    ]
    for cname, sub_df, bkey in (
        ("Manakov2022_leftout", df_man, "Manakov2022_leftout_mirna_clustered"),
        ("Klimentova2022_test", df_klim, "Klimentova2022_test_mirna_clustered"),
    ):
        y_c = sub_df["label"].to_numpy(dtype=int)
        raw_ps = {}
        for comp_name, ma, mb in pairs_to_test:
            res = clustered_bootstrap_comparison(
                y_c, cal_preds[cname][ma], cal_preds[cname][mb], sub_df["miRNA"], n_bootstrap=2000, seed=42, tost_margin=0.01
            )
            boot_out[bkey][comp_name] = res
            raw_ps[comp_name] = res["p_raw_aps"]
        holm_ps = holm_bonferroni(raw_ps)
        for comp_name, hp in holm_ps.items():
            boot_out[bkey][comp_name]["p_holm_aps"] = hp

    out_frames = []
    for cname, sub_df, dmask in (("Manakov2022_leftout", df_man, man_disj_mask), ("Klimentova2022_test", df_klim, klim_disj_mask)):
        f = sub_df[["dataset", "miRNA", "target", "label", "seed_type"]].copy()
        f["is_target_disjoint_from_mirbench_train"] = dmask
        for mname, arr in cal_preds[cname].items():
            f[f"prob_{mname}"] = arr
        out_frames.append(f)
    pd.concat(out_frames, ignore_index=True).to_parquet(OUT_DIR / "mirbench_scale_predictions.parquet", index=False)

    ckpt_entries = [
        {"filename": p.name, "size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
        for p in sorted(CKPT_DIR.glob("*.pt"))
    ]
    (CKPT_DIR / "manifest.json").write_text(
        json.dumps({"num_checkpoints": len(ckpt_entries), "checkpoints": ckpt_entries}, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "mirbench_scale_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    (OUT_DIR / "mirbench_scale_bootstrap.json").write_text(json.dumps(boot_out, indent=2), encoding="utf-8")

    print("\n=== HEADLINE RESULTS (miRBench Full-Scale Retrain vs. Baselines) ===", flush=True)
    for cname in ("Manakov2022_leftout", "Klimentova2022_test"):
        print(f"\n[{cname}]", flush=True)
        for mname in ("MB_NoGraph_LUPI_Ensemble", "MB_NoGraph_LUPI_Seed42", "MB_NoGraph_Native_Ensemble", "MB_DuplexOnly_Seed42", "NoGraph_Ensemble", "miRBind2", "miRBenchCNN"):
            d = metrics_out["cohorts"][cname][mname]
            print(f"  {mname:30s} | APS={d['aps']:.4f}  AUROC={d['auroc']:.4f}  Brier={d['brier']:.4f}  ECE={d['ece']:.4f}", flush=True)
    print(f"\n[DONE] Total elapsed: {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
