"""End-to-end Stage 2 pipeline: 2D disjoint splits, CSR window precompute, 3-seed training & eval."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from unified_cleanroom.config import STAGE1_DATA_DIR, STAGE2_CKPT_DIR, STAGE2_DIR  # noqa: E402
from unified_cleanroom.data.stage2_dataset import (  # noqa: E402
    CSRUTRDataset,
    build_or_load_csr_cache,
    build_or_load_vienna_precomp,
    load_dynamic_bayes_shift,
    make_csr_collate_fn,
)
from unified_cleanroom.data.stage2_splits import (  # noqa: E402
    build_stage2_2d_disjoint_split,
    check_stage2_leakage,
    extract_7mer_m8_seed,
)
from unified_cleanroom.eval.stage2_metrics import (  # noqa: E402
    REPRESSION_THRESHOLD,
    align_targetscan_and_predict_mirbind2_v4,
    compute_stage2_regression_metrics,
    compute_track1_zeroshot_predictions,
    fast_delong_two_sided,
    paired_bootstrap_ap_diff,
    williams_test_dependent_correlations,
)
from unified_cleanroom.models.geotarget_stage2 import Stage2WindowEncoder  # noqa: E402
from unified_cleanroom.train.trainer_stage2 import (  # noqa: E402
    train_geotarget_3utr_seed,
    write_stage2_checkpoint_manifest,
)


def _assert_clean_json(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at JSON path {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_clean_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_clean_json(v, f"{path}[{i}]")


def _write_json(path: Path, payload: object) -> None:
    _assert_clean_json(payload, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _paired_comparison(
    y: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    n_boot_ap: int = 2000,
) -> dict:
    y_bin = (y < REPRESSION_THRESHOLD).astype(int)
    return {
        "n_samples": int(len(y)),
        "williams": williams_test_dependent_correlations(y, p1, p2),
        "delong": fast_delong_two_sided(y_bin, -p1, -p2),
        "paired_bootstrap_ap": paired_bootstrap_ap_diff(y, p1, p2, n_boot=n_boot_ap, seed=42),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run unified_cleanroom Stage 2 pipeline.")
    parser.add_argument("--dry-run", action="store_true", help="Fast pre-flight run on small subset.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=64)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--vienna-only", action="store_true", help="Precompute CPU-only ViennaRNA stems & 6D physics and exit.")
    args = parser.parse_args()

    t_start = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.dry_run:
        out_dir = STAGE2_DIR.parent / "stage2_dry_run"
        ckpt_dir = out_dir / "checkpoints"
        cache_dir = STAGE1_DATA_DIR / "stage2_dry_run_cache"
        epochs = 2
        n_boot = 50
        workers = min(4, args.num_workers)
        seeds = seeds[:1]
    else:
        out_dir = STAGE2_DIR
        ckpt_dir = STAGE2_CKPT_DIR
        cache_dir = STAGE1_DATA_DIR
        epochs = args.epochs
        n_boot = args.n_boot
        workers = args.num_workers

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Stage 2] Device={device} | dry_run={args.dry_run} | epochs={epochs} | seeds={seeds} | workers={workers}", flush=True)

    pi_train, bayes_log_shift = load_dynamic_bayes_shift()
    print(f"[Stage 2] Dynamic D9 calibration: PI_TRAIN={pi_train:.12f}, BAYES_LOG_SHIFT={bayes_log_shift:.12f}", flush=True)

    split_manifest, df_ag, df_mc, tr_idx, va_idx, mc_disj_idx = build_stage2_2d_disjoint_split(
        val_utr_frac=0.20,
        n_val_mir=15,
        seed=42,
        save_artifacts=(not args.dry_run),
    )
    print(
        f"[Stage 2] 2D Block-Disjoint Split: train={len(tr_idx):,}, val={len(va_idx):,}, "
        f"dropped={split_manifest['n_dropped_cross']:,} | McGeary utr_disjoint={len(mc_disj_idx):,}/{len(df_mc):,}",
        flush=True,
    )

    is_utr_disj_full = np.zeros(len(df_mc), dtype=bool)
    is_utr_disj_full[mc_disj_idx] = True

    if args.dry_run:
        ag_tr_short = tr_idx[df_ag.iloc[tr_idx]["utr3"].astype(str).str.len().to_numpy() <= 200]
        ag_va_short = va_idx[df_ag.iloc[va_idx]["utr3"].astype(str).str.len().to_numpy() <= 200]
        tr_idx_run = ag_tr_short[:16] if len(ag_tr_short) >= 16 else tr_idx[:16]
        va_idx_run = ag_va_short[:8] if len(ag_va_short) >= 8 else va_idx[:8]
        # Pick short rows spanning all 7 miRNAs plus repressed rows so canonical/non-canonical/disjoint are non-empty
        short_mc = df_mc[df_mc["UTR_sequence"].astype(str).str.len() <= 200]
        mc_per_mir = short_mc.groupby("miRNA", sort=False).head(2).index.to_numpy(dtype=np.int64)
        mc_repr = short_mc.sort_values("log2fc").head(14).index.to_numpy(dtype=np.int64)
        mc_sel = np.unique(np.concatenate([mc_per_mir, mc_repr]))
        df_tr = df_ag.iloc[tr_idx_run].reset_index(drop=True)
        df_va = df_ag.iloc[va_idx_run].reset_index(drop=True)
        df_te = df_mc.iloc[mc_sel].reset_index(drop=True)
        is_utr_disj = is_utr_disj_full[mc_sel]
    else:
        df_tr = df_ag.iloc[tr_idx].reset_index(drop=True)
        df_va = df_ag.iloc[va_idx].reset_index(drop=True)
        df_te = df_mc.reset_index(drop=True)
        is_utr_disj = is_utr_disj_full

    # Precompute CSR caches using frozen M2 Stage 1 encoders (or CPU-only ViennaRNA precompute)
    force = args.force_recompute
    if args.vienna_only:
        build_or_load_vienna_precomp(
            split_name="Agarwal2015_train_2D",
            utr_seqs=df_tr["utr3"].astype(str).tolist(),
            mirna_seqs=df_tr["miRNA"].astype(str).tolist(),
            labels=df_tr["log2fc"].to_numpy(dtype=np.float32),
            vienna_cache_path=cache_dir / "stage2_agarwal_train_csr_vienna.pt",
            num_workers=workers,
            compute_all_physics6d=False,
            force_recompute=force,
        )
        build_or_load_vienna_precomp(
            split_name="Agarwal2015_val_2D",
            utr_seqs=df_va["utr3"].astype(str).tolist(),
            mirna_seqs=df_va["miRNA"].astype(str).tolist(),
            labels=df_va["log2fc"].to_numpy(dtype=np.float32),
            vienna_cache_path=cache_dir / "stage2_agarwal_val_csr_vienna.pt",
            num_workers=workers,
            compute_all_physics6d=False,
            force_recompute=force,
        )
        build_or_load_vienna_precomp(
            split_name="McGeary2019_test",
            utr_seqs=df_te["UTR_sequence"].astype(str).tolist(),
            mirna_seqs=df_te["miRNA_sequence"].astype(str).tolist(),
            labels=df_te["log2fc"].to_numpy(dtype=np.float32),
            vienna_cache_path=cache_dir / "stage2_mcgeary_test_csr_vienna.pt",
            num_workers=workers,
            compute_all_physics6d=True,
            force_recompute=force,
        )
        print(f"[Stage 2] Vienna-only precompute complete in {time.monotonic() - t_start:.1f}s.", flush=True)
        return 0

    win_encoder = Stage2WindowEncoder(device=device)

    tr_cache = build_or_load_csr_cache(
        split_name="Agarwal2015_train_2D",
        utr_seqs=df_tr["utr3"].astype(str).tolist(),
        mirna_seqs=df_tr["miRNA"].astype(str).tolist(),
        labels=df_tr["log2fc"].to_numpy(dtype=np.float32),
        window_encoder=win_encoder,
        bayes_log_shift=bayes_log_shift,
        cache_path=cache_dir / "stage2_agarwal_train_csr.pt",
        num_workers=workers,
        compute_all_physics6d=False,
        force_recompute=force,
    )
    va_cache = build_or_load_csr_cache(
        split_name="Agarwal2015_val_2D",
        utr_seqs=df_va["utr3"].astype(str).tolist(),
        mirna_seqs=df_va["miRNA"].astype(str).tolist(),
        labels=df_va["log2fc"].to_numpy(dtype=np.float32),
        window_encoder=win_encoder,
        bayes_log_shift=bayes_log_shift,
        cache_path=cache_dir / "stage2_agarwal_val_csr.pt",
        num_workers=workers,
        compute_all_physics6d=False,
        force_recompute=force,
    )
    te_cache = build_or_load_csr_cache(
        split_name="McGeary2019_test",
        utr_seqs=df_te["UTR_sequence"].astype(str).tolist(),
        mirna_seqs=df_te["miRNA_sequence"].astype(str).tolist(),
        labels=df_te["log2fc"].to_numpy(dtype=np.float32),
        window_encoder=win_encoder,
        bayes_log_shift=bayes_log_shift,
        cache_path=cache_dir / "stage2_mcgeary_test_csr.pt",
        num_workers=workers,
        compute_all_physics6d=True,
        force_recompute=force,
    )

    del win_encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Track 1 Zero-Shot predictions
    print("[Stage 2] Computing Track 1 zero-shot predictions...", flush=True)
    track1_preds = compute_track1_zeroshot_predictions(
        test_cache=te_cache,
        utr_seqs=df_te["UTR_sequence"].astype(str).tolist(),
        mirna_seqs=df_te["miRNA_sequence"].astype(str).tolist(),
        bayes_log_shift=bayes_log_shift,
        device=device,
    )

    # Official miRBind2-3UTR V4 & TargetScan 8.0 Alignment
    print("[Stage 2] Running miRBind2-3UTR V4 and TargetScan 8.0 alignment...", flush=True)
    pred_mb_v4, ts_weighted, ts_context, is_ts_aligned, align_stats = align_targetscan_and_predict_mirbind2_v4(
        df_test=df_te,
        device=device,
        tmp_dir=out_dir,
        batch_size=128 if device.type == "cuda" else 32,
    )
    is_canonical = is_ts_aligned & (np.abs(np.nan_to_num(ts_weighted, nan=0.0)) > 1e-8)
    is_non_canonical = is_ts_aligned & (~is_canonical)
    print(
        f"[Stage 2] Cohort counts: full={len(df_te):,}, ts_aligned={int(is_ts_aligned.sum()):,}, "
        f"canonical={int(is_canonical.sum()):,}, non_canonical={int(is_non_canonical.sum()):,}, "
        f"utr_disjoint={int(is_utr_disj.sum()):,}",
        flush=True,
    )

    # Track 2: Multi-Seed GeoTarget-3UTR Training
    tr_ds = CSRUTRDataset(tr_cache)
    va_ds = CSRUTRDataset(va_cache)
    te_ds = CSRUTRDataset(te_cache)
    bs_tr = min(args.batch_size, max(8, len(tr_ds)))
    num_dl_workers = 0 if args.dry_run else 2
    train_loader = DataLoader(
        tr_ds,
        batch_size=bs_tr,
        shuffle=True,
        num_workers=num_dl_workers,
        collate_fn=make_csr_collate_fn(tr_ds),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        va_ds,
        batch_size=bs_tr * 2,
        shuffle=False,
        num_workers=num_dl_workers,
        collate_fn=make_csr_collate_fn(va_ds),
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        te_ds,
        batch_size=bs_tr * 2,
        shuffle=False,
        num_workers=num_dl_workers,
        collate_fn=make_csr_collate_fn(te_ds),
        pin_memory=(device.type == "cuda"),
    )

    seed_preds: dict[int, np.ndarray] = {}
    seed_infos: dict[str, dict] = {}
    for s in seeds:
        preds_s, info_s = train_geotarget_3utr_seed(
            seed=s,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            epochs=epochs,
            lr=5.0e-4,
            ckpt_dir=ckpt_dir,
        )
        seed_preds[s] = preds_s
        seed_infos[f"seed_{s}"] = info_s

    pred_gt_ens = np.mean([seed_preds[s] for s in seeds], axis=0)
    ckpt_manifest_path = write_stage2_checkpoint_manifest(ckpt_dir=ckpt_dir, seed_infos=seed_infos)
    print(f"[Stage 2] Checkpoint manifest written: {ckpt_manifest_path}", flush=True)

    # Assemble stage2_predictions.parquet
    y_test = df_te["log2fc"].to_numpy(dtype=np.float64)
    mirna_seeds = [extract_7mer_m8_seed(x) or "" for x in df_te["miRNA_sequence"].tolist()]

    preds_df = pd.DataFrame(
        {
            "miRNA": df_te["miRNA"].astype(str),
            "mirna_seed": mirna_seeds,
            "RefSeq_ID": df_te["RefSeq_ID"].astype(str),
            "UTR_sequence": df_te["UTR_sequence"].astype(str),
            "log2fc": y_test,
            "is_ts_aligned": is_ts_aligned.astype(bool),
            "is_canonical": is_canonical.astype(bool),
            "is_non_canonical": is_non_canonical.astype(bool),
            "is_utr_disjoint": is_utr_disj.astype(bool),
        }
    )

    full_models: dict[str, tuple[np.ndarray, bool]] = {
        "GeoTarget_3UTR": (pred_gt_ens, True),
        **{f"GeoTarget_3UTR_Seed{s}": (seed_preds[s], True) for s in seeds},
        "miRBind2_3UTR": (pred_mb_v4, True),
        **{k: (v, False) for k, v in track1_preds.items()},
    }
    for col_name, (vec, _) in full_models.items():
        preds_df[col_name] = vec
    preds_df["TargetScan_Weighted_ContextPP"] = ts_weighted
    preds_df["TargetScan_ContextPP"] = ts_context

    parquet_path = out_dir / "stage2_predictions.parquet"
    tmp_pq = parquet_path.with_suffix(".parquet.tmp")
    preds_df.to_parquet(tmp_pq, index=False)
    tmp_pq.replace(parquet_path)
    print(f"[Stage 2] Saved {parquet_path} shape={preds_df.shape}", flush=True)

    # Evaluate cohorts
    cohort_masks: dict[str, np.ndarray] = {
        "full": np.ones(len(df_te), dtype=bool),
        "ts_aligned": is_ts_aligned,
        "canonical": is_canonical,
        "non_canonical": is_non_canonical,
        "utr_disjoint": is_utr_disj,
    }

    cohorts_json: dict[str, dict] = {}
    for cname, cmask in cohort_masks.items():
        c_dict: dict[str, dict] = {}
        y_sub = y_test[cmask]
        for mname, (vec, is_cal) in full_models.items():
            c_dict[mname] = compute_stage2_regression_metrics(
                y_sub,
                vec[cmask],
                is_calibrated_fc=is_cal,
                n_boot=n_boot if cname in ("full", "ts_aligned", "utr_disjoint") else min(n_boot, 2000),
                seed=42,
            )

        if cname == "full":
            reason = (
                "TargetScan 8.0 aligns unambiguously on "
                f"{int(is_ts_aligned.sum()):,} / {len(df_te):,} McGeary2019 pairs; "
                "evaluated strictly on aligned rows in ts_aligned, canonical, non_canonical, and utr_disjoint."
            )
            c_dict["TargetScan_Weighted_ContextPP"] = {"excluded": True, "reason": reason}
            c_dict["TargetScan_ContextPP"] = {"excluded": True, "reason": reason}
        else:
            ts_sub_mask = cmask & is_ts_aligned
            if int(ts_sub_mask.sum()) >= 2:
                y_ts = y_test[ts_sub_mask]
                c_dict["TargetScan_Weighted_ContextPP"] = compute_stage2_regression_metrics(
                    y_ts,
                    ts_weighted[ts_sub_mask],
                    is_calibrated_fc=True,
                    n_boot=n_boot if cname in ("ts_aligned", "utr_disjoint") else min(n_boot, 2000),
                    seed=42,
                )
                c_dict["TargetScan_ContextPP"] = compute_stage2_regression_metrics(
                    y_ts,
                    ts_context[ts_sub_mask],
                    is_calibrated_fc=True,
                    n_boot=n_boot if cname in ("ts_aligned", "utr_disjoint") else min(n_boot, 2000),
                    seed=42,
                )
        cohorts_json[cname] = c_dict

    # Statistical tests (OUTSIDE "cohorts" at top level)
    williams_summary: dict[str, dict] = {}
    delong_summary: dict[str, dict] = {}
    paired_ap_summary: dict[str, dict] = {}

    comparisons = {
        "GeoTarget_3UTR_vs_miRBind2_3UTR_full": (cohort_masks["full"], pred_gt_ens, pred_mb_v4),
        "GeoTarget_3UTR_vs_miRBind2_3UTR_ts_aligned": (is_ts_aligned, pred_gt_ens, pred_mb_v4),
        "GeoTarget_3UTR_vs_TargetScan_Weighted_ts_aligned": (is_ts_aligned, pred_gt_ens, ts_weighted),
        "GeoTarget_3UTR_vs_miRBind2_3UTR_utr_disjoint": (is_utr_disj, pred_gt_ens, pred_mb_v4),
        "GeoTarget_3UTR_vs_TargetScan_Weighted_utr_disjoint": (
            is_utr_disj & is_ts_aligned,
            pred_gt_ens,
            ts_weighted,
        ),
        "ZeroShot_GeoTarget_NoGraph_MaxSite_vs_CanonicalSeed_full": (
            cohort_masks["full"],
            track1_preds["ZeroShot_GeoTarget_NoGraph_MaxSite"],
            track1_preds["CanonicalSeed"],
        ),
        "ZeroShot_GeoTarget_NoGraph_vs_ZeroShot_miRBind2_SiteCNN_full": (
            cohort_masks["full"],
            track1_preds["ZeroShot_GeoTarget_NoGraph"],
            track1_preds["ZeroShot_miRBind2_SiteCNN"],
        ),
    }
    for comp_name, (msk, p1, p2) in comparisons.items():
        if int(msk.sum()) >= 10:
            res_c = _paired_comparison(y_test[msk], p1[msk], p2[msk], n_boot_ap=min(n_boot, 2000))
            williams_summary[comp_name] = res_c["williams"]
            delong_summary[comp_name] = res_c["delong"]
            paired_ap_summary[comp_name] = res_c["paired_bootstrap_ap"]

    metrics_payload = {
        "cohorts": cohorts_json,
        "williams": williams_summary,
        "delong": delong_summary,
        "paired_bootstrap_ap": paired_ap_summary,
        "dynamic_calibration_d9": {
            "pi_train": float(pi_train),
            "bayes_log_shift": float(bayes_log_shift),
        },
        "targetscan_alignment": align_stats,
        "stage2_split_summary": split_manifest,
        "agarwal2015_training_seeds": seed_infos,
        "elapsed_seconds": float(time.monotonic() - t_start),
    }
    _write_json(out_dir / "stage2_metrics.json", metrics_payload)

    utr_disj_payload = {
        "refseq_overlap": 0,
        "utr_overlap": 0,
        "n_samples": int(is_utr_disj.sum()),
        "n_ts_aligned": int((is_utr_disj & is_ts_aligned).sum()),
        "n_canonical": int((is_utr_disj & is_canonical).sum()),
        "n_non_canonical": int((is_utr_disj & is_non_canonical).sum()),
        "models": cohorts_json["utr_disjoint"],
    }
    _write_json(out_dir / "stage2_utr_disjoint.json", utr_disj_payload)

    # Flat per-miRNA JSON: {miRNA: {model: {...}}}
    per_mirna_payload: dict[str, dict] = {}
    for mir_name, grp in preds_df.groupby("miRNA", sort=False):
        idx = grp.index.to_numpy(dtype=np.int64)
        yg = y_test[idx]
        m_dict: dict[str, dict] = {}
        for mname, (vec, is_cal) in full_models.items():
            m_dict[mname] = compute_stage2_regression_metrics(
                yg,
                vec[idx],
                is_calibrated_fc=is_cal,
                n_boot=0,
                seed=42,
            )
        ts_idx_m = idx[is_ts_aligned[idx]]
        if len(ts_idx_m) >= 2:
            m_dict["TargetScan_Weighted_ContextPP"] = compute_stage2_regression_metrics(
                y_test[ts_idx_m],
                ts_weighted[ts_idx_m],
                is_calibrated_fc=True,
                n_boot=0,
                seed=42,
            )
            m_dict["TargetScan_ContextPP"] = compute_stage2_regression_metrics(
                y_test[ts_idx_m],
                ts_context[ts_idx_m],
                is_calibrated_fc=True,
                n_boot=0,
                seed=42,
            )
        per_mirna_payload[str(mir_name)] = m_dict
    _write_json(out_dir / "stage2_per_mirna.json", per_mirna_payload)

    if not args.dry_run:
        leak_summary = check_stage2_leakage(root=PROJECT_ROOT)
        print(f"[Stage 2] Leakage check passed: {leak_summary}", flush=True)

    print(
        f"[Stage 2] DONE in {time.monotonic() - t_start:.1f}s. "
        f"GeoTarget_3UTR full r={cohorts_json['full']['GeoTarget_3UTR']['pearson_r']:.4f}, "
        f"ts_aligned r={cohorts_json['ts_aligned']['GeoTarget_3UTR']['pearson_r']:.4f}, "
        f"utr_disjoint r={cohorts_json['utr_disjoint']['GeoTarget_3UTR']['pearson_r']:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
