"""Distributed multi-node CPU execution wrapper for unified_cleanroom Stage 2 pipeline."""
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
    AGARWAL_TRAIN_PKL,
    MCGEARY_TEST_TSV,
    STAGE2_SPLIT_MANIFEST,
    build_stage2_2d_disjoint_split,
    check_stage2_leakage,
    extract_7mer_m8_seed,
)
from unified_cleanroom.eval.stage2_metrics import (  # noqa: E402
    REPRESSION_THRESHOLD,
    align_targetscan_from_v4,
    compute_stage2_regression_metrics,
    compute_track1_zeroshot_predictions,
    fast_delong_two_sided,
    paired_bootstrap_ap_diff,
    predict_mirbind2_v4,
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


def _atomic_torch_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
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


def _resolve_dirs(dry_run: bool) -> tuple[Path, Path, Path, Path, Path, Path]:
    if dry_run:
        out_dir = STAGE2_DIR.parent / "stage2_dry_run"
        ckpt_dir = out_dir / "checkpoints"
        cache_dir = STAGE1_DATA_DIR / "stage2_dry_run_cache"
        split_dir = cache_dir
        manifest_path = out_dir / "stage2_split_manifest.json"
    else:
        out_dir = STAGE2_DIR
        ckpt_dir = STAGE2_CKPT_DIR
        cache_dir = STAGE1_DATA_DIR
        split_dir = STAGE1_DATA_DIR
        manifest_path = STAGE2_SPLIT_MANIFEST
    shard_dir = cache_dir / "stage2_shards"
    return out_dir, ckpt_dir, cache_dir, shard_dir, split_dir, manifest_path


def merge_csr_shards(shard_paths: list[Path]) -> dict:
    """Merge contiguous CSR cache shards into a single CSR cache dictionary."""
    parts = [torch.load(p, map_location="cpu", weights_only=False) for p in shard_paths]
    offsets_list = [np.array([0], dtype=np.int64)]
    running = 0
    for d in parts:
        off = d["offsets"]
        offsets_list.append(off[1:] + running)
        running += int(off[-1])

    return {
        "offsets": np.concatenate(offsets_list, axis=0),
        "emb_f16": np.concatenate([d["emb_f16"] for d in parts], axis=0),
        "aux_f16": np.concatenate([d["aux_f16"] for d in parts], axis=0),
        "global_feats": np.concatenate([d["global_feats"] for d in parts], axis=0),
        "labels": np.concatenate([d["labels"] for d in parts], axis=0),
        "canonical_seed_scores": np.concatenate([d["canonical_seed_scores"] for d in parts], axis=0),
        "z_dup_all": np.concatenate([d["z_dup_all"] for d in parts], axis=0),
        "stem_bits": None,
        "t_tok": None,
        "m_tok": None,
        "phys6d": None,
    }


def run_prep(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    out_dir, ckpt_dir, cache_dir, shard_dir, split_dir, manifest_path = _resolve_dirs(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    split_manifest, _, _, tr_idx, va_idx, mc_disj_idx = build_stage2_2d_disjoint_split(
        val_utr_frac=0.20,
        n_val_mir=15,
        seed=42,
        save_artifacts=(not args.dry_run),
    )
    if args.dry_run:
        np.save(split_dir / "stage2_train_indices.npy", tr_idx)
        np.save(split_dir / "stage2_val_indices.npy", va_idx)
        np.save(split_dir / "stage2_mcgeary_utr_disjoint_indices.npy", mc_disj_idx)
        _write_json(manifest_path, split_manifest)

    print(
        f"[Stage 2 Prep] dry_run={args.dry_run} | train={len(tr_idx):,}, val={len(va_idx):,}, "
        f"dropped={split_manifest['n_dropped_cross']:,}, mcgeary_utr_disjoint={len(mc_disj_idx):,} "
        f"in {time.monotonic() - t0:.1f}s -> {manifest_path}",
        flush=True,
    )
    return 0


def run_shard(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    total_shards = args.n_train_shards + 1 + args.n_test_shards
    if args.shard_id < 0 or args.shard_id >= total_shards:
        raise ValueError(f"--shard-id must be in [0, {total_shards - 1}], got {args.shard_id}")

    _, _, _, shard_dir, split_dir, _ = _resolve_dirs(args.dry_run)
    shard_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    workers = min(4, args.num_workers) if args.dry_run else args.num_workers

    _, bayes_log_shift = load_dynamic_bayes_shift()

    if args.shard_id < args.n_train_shards:
        tr_idx = np.load(split_dir / "stage2_train_indices.npy")
        if args.dry_run:
            tr_idx = tr_idx[:120]
        n_total = len(tr_idx)
        s = (n_total * args.shard_id) // args.n_train_shards
        e = (n_total * (args.shard_id + 1)) // args.n_train_shards
        sub_idx = tr_idx[s:e]

        df_ag = pd.read_pickle(AGARWAL_TRAIN_PKL).reset_index(drop=True)
        df_sub = df_ag.iloc[sub_idx].reset_index(drop=True)
        del df_ag

        out_csr = shard_dir / f"agarwal_train_shard_{args.shard_id:02d}.pt"
        v_path = shard_dir / f"agarwal_train_shard_{args.shard_id:02d}_vienna.pt"
        split_name = f"Agarwal2015_train_s{args.shard_id:02d}"
        print(
            f"[Train Shard {args.shard_id:02d}/{args.n_train_shards}] Rows {s:,}..{e:,} "
            f"({len(df_sub):,} pairs) with {workers} workers",
            flush=True,
        )

        if out_csr.exists() and not args.force_recompute:
            print(f"[Train Shard {args.shard_id:02d}] Cached CSR already exists -> {out_csr}", flush=True)
            return 0

        utr_seqs = df_sub["utr3"].astype(str).tolist()
        mirna_seqs = df_sub["miRNA"].astype(str).tolist()
        labels = df_sub["log2fc"].to_numpy(dtype=np.float32)

        build_or_load_vienna_precomp(
            split_name=split_name,
            utr_seqs=utr_seqs,
            mirna_seqs=mirna_seqs,
            labels=labels,
            vienna_cache_path=v_path,
            num_workers=workers,
            compute_all_physics6d=False,
            force_recompute=args.force_recompute,
        )
        torch.set_num_threads(workers)
        win_encoder = Stage2WindowEncoder(device=device)
        if args.force_recompute and out_csr.exists():
            out_csr.unlink()
        build_or_load_csr_cache(
            split_name=split_name,
            utr_seqs=utr_seqs,
            mirna_seqs=mirna_seqs,
            labels=labels,
            window_encoder=win_encoder,
            bayes_log_shift=bayes_log_shift,
            cache_path=out_csr,
            num_workers=workers,
            compute_all_physics6d=False,
            force_recompute=False,
            vienna_cache_path=v_path,
        )
        print(f"[Train Shard {args.shard_id:02d}] Done in {time.monotonic() - t0:.1f}s -> {out_csr}", flush=True)
        return 0

    if args.shard_id == args.n_train_shards:
        va_idx = np.load(split_dir / "stage2_val_indices.npy")
        if args.dry_run:
            va_idx = va_idx[:60]

        df_ag = pd.read_pickle(AGARWAL_TRAIN_PKL).reset_index(drop=True)
        df_sub = df_ag.iloc[va_idx].reset_index(drop=True)
        del df_ag

        out_csr = shard_dir / "agarwal_val_shard.pt"
        v_path = shard_dir / "agarwal_val_shard_vienna.pt"
        split_name = "Agarwal2015_val_2D"
        print(f"[Val Shard] {len(df_sub):,} pairs with {workers} workers", flush=True)

        if out_csr.exists() and not args.force_recompute:
            print(f"[Val Shard] Cached CSR already exists -> {out_csr}", flush=True)
            return 0

        utr_seqs = df_sub["utr3"].astype(str).tolist()
        mirna_seqs = df_sub["miRNA"].astype(str).tolist()
        labels = df_sub["log2fc"].to_numpy(dtype=np.float32)

        build_or_load_vienna_precomp(
            split_name=split_name,
            utr_seqs=utr_seqs,
            mirna_seqs=mirna_seqs,
            labels=labels,
            vienna_cache_path=v_path,
            num_workers=workers,
            compute_all_physics6d=False,
            force_recompute=args.force_recompute,
        )
        torch.set_num_threads(workers)
        win_encoder = Stage2WindowEncoder(device=device)
        if args.force_recompute and out_csr.exists():
            out_csr.unlink()
        build_or_load_csr_cache(
            split_name=split_name,
            utr_seqs=utr_seqs,
            mirna_seqs=mirna_seqs,
            labels=labels,
            window_encoder=win_encoder,
            bayes_log_shift=bayes_log_shift,
            cache_path=out_csr,
            num_workers=workers,
            compute_all_physics6d=False,
            force_recompute=False,
            vienna_cache_path=v_path,
        )
        print(f"[Val Shard] Done in {time.monotonic() - t0:.1f}s -> {out_csr}", flush=True)
        return 0

    te_idx = args.shard_id - (args.n_train_shards + 1)
    df_mc = pd.read_csv(MCGEARY_TEST_TSV, sep="\t").reset_index(drop=True)
    if args.dry_run:
        df_mc = df_mc.iloc[:50].reset_index(drop=True)
    n_total = len(df_mc)
    s = (n_total * te_idx) // args.n_test_shards
    e = (n_total * (te_idx + 1)) // args.n_test_shards
    df_sub = df_mc.iloc[s:e].reset_index(drop=True)
    del df_mc

    out_csr = shard_dir / f"mcgeary_csr_shard_{te_idx:02d}.pt"
    v_path = shard_dir / f"mcgeary_csr_shard_{te_idx:02d}_vienna.pt"
    out_pred = shard_dir / f"mcgeary_preds_shard_{te_idx:02d}.pt"
    split_name = f"McGeary2019_test_s{te_idx:02d}"
    print(
        f"[Test Shard {te_idx:02d}/{args.n_test_shards}] Rows {s:,}..{e:,} "
        f"({len(df_sub):,} pairs) with {workers} workers",
        flush=True,
    )

    if out_csr.exists() and out_pred.exists() and not args.force_recompute:
        print(f"[Test Shard {te_idx:02d}] Cached CSR + preds already exist -> {out_pred}", flush=True)
        return 0

    utr_seqs = df_sub["UTR_sequence"].astype(str).tolist()
    mirna_seqs = df_sub["miRNA_sequence"].astype(str).tolist()
    labels = df_sub["log2fc"].to_numpy(dtype=np.float32)

    build_or_load_vienna_precomp(
        split_name=split_name,
        utr_seqs=utr_seqs,
        mirna_seqs=mirna_seqs,
        labels=labels,
        vienna_cache_path=v_path,
        num_workers=workers,
        compute_all_physics6d=True,
        force_recompute=args.force_recompute,
    )
    torch.set_num_threads(workers)
    win_encoder = Stage2WindowEncoder(device=device)
    if out_csr.exists():
        existing = torch.load(out_csr, map_location="cpu", weights_only=False)
        if args.force_recompute or existing.get("phys6d") is None:
            out_csr.unlink()
        del existing

    te_cache = build_or_load_csr_cache(
        split_name=split_name,
        utr_seqs=utr_seqs,
        mirna_seqs=mirna_seqs,
        labels=labels,
        window_encoder=win_encoder,
        bayes_log_shift=bayes_log_shift,
        cache_path=out_csr,
        num_workers=workers,
        compute_all_physics6d=True,
        force_recompute=False,
        vienna_cache_path=v_path,
    )
    del win_encoder

    track1_preds = compute_track1_zeroshot_predictions(
        test_cache=te_cache,
        utr_seqs=utr_seqs,
        mirna_seqs=mirna_seqs,
        bayes_log_shift=bayes_log_shift,
        device=device,
    )
    pred_mb_v4, v4_val_pearson = predict_mirbind2_v4(
        df_test=df_sub,
        device=device,
        tmp_dir=shard_dir,
        batch_size=32,
    )

    te_cache["stem_bits"] = None
    te_cache["t_tok"] = None
    te_cache["m_tok"] = None
    te_cache["phys6d"] = None
    _atomic_torch_save(te_cache, out_csr)
    _atomic_torch_save(
        {
            "track1_preds": track1_preds,
            "pred_mb_v4": pred_mb_v4,
            "v4_val_pearson": float(v4_val_pearson),
        },
        out_pred,
    )
    print(f"[Test Shard {te_idx:02d}] Done in {time.monotonic() - t0:.1f}s -> {out_pred}", flush=True)
    return 0


def run_finalize(args: argparse.Namespace) -> int:
    t_start = time.monotonic()
    out_dir, ckpt_dir, cache_dir, shard_dir, split_dir, manifest_path = _resolve_dirs(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.dry_run:
        epochs = 2
        n_boot = 50
        workers = min(4, args.num_workers)
        seeds = seeds[:1]
    else:
        epochs = args.epochs
        n_boot = args.n_boot
        workers = args.num_workers

    if device.type == "cpu":
        torch.set_num_threads(workers)

    print(
        f"[Stage 2 Finalize] Device={device} | dry_run={args.dry_run} | epochs={epochs} | "
        f"seeds={seeds} | workers={workers}",
        flush=True,
    )

    pi_train, bayes_log_shift = load_dynamic_bayes_shift()
    print(
        f"[Stage 2 Finalize] Dynamic D9 calibration: PI_TRAIN={pi_train:.12f}, "
        f"BAYES_LOG_SHIFT={bayes_log_shift:.12f}",
        flush=True,
    )

    split_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tr_idx = np.load(split_dir / "stage2_train_indices.npy")
    va_idx = np.load(split_dir / "stage2_val_indices.npy")
    mc_disj_idx = np.load(split_dir / "stage2_mcgeary_utr_disjoint_indices.npy")

    df_ag = pd.read_pickle(AGARWAL_TRAIN_PKL).reset_index(drop=True)
    df_mc = pd.read_csv(MCGEARY_TEST_TSV, sep="\t").reset_index(drop=True)

    is_utr_disj_full = np.zeros(len(df_mc), dtype=bool)
    is_utr_disj_full[mc_disj_idx] = True

    if args.dry_run:
        tr_idx = tr_idx[:120]
        va_idx = va_idx[:60]
        df_te = df_mc.iloc[:50].reset_index(drop=True)
        is_utr_disj = is_utr_disj_full[:50]
    else:
        df_te = df_mc.reset_index(drop=True)
        is_utr_disj = is_utr_disj_full

    df_tr = df_ag.iloc[tr_idx].reset_index(drop=True)
    df_va = df_ag.iloc[va_idx].reset_index(drop=True)
    del df_ag, df_mc

    print(
        f"[Stage 2 Finalize] Merging {args.n_train_shards} train shards, 1 val shard, "
        f"and {args.n_test_shards} test shards...",
        flush=True,
    )
    tr_cache = merge_csr_shards([shard_dir / f"agarwal_train_shard_{i:02d}.pt" for i in range(args.n_train_shards)])
    va_cache = torch.load(shard_dir / "agarwal_val_shard.pt", map_location="cpu", weights_only=False)
    te_cache = merge_csr_shards([shard_dir / f"mcgeary_csr_shard_{i:02d}.pt" for i in range(args.n_test_shards)])

    te_pred_parts = [
        torch.load(shard_dir / f"mcgeary_preds_shard_{i:02d}.pt", map_location="cpu", weights_only=False)
        for i in range(args.n_test_shards)
    ]
    t1_keys = list(te_pred_parts[0]["track1_preds"].keys())
    track1_preds = {k: np.concatenate([p["track1_preds"][k] for p in te_pred_parts], axis=0) for k in t1_keys}
    pred_mb_v4 = np.concatenate([p["pred_mb_v4"] for p in te_pred_parts], axis=0)
    v4_val_pearson = float(te_pred_parts[0]["v4_val_pearson"])

    assert len(tr_cache["labels"]) == len(df_tr), f"Train len mismatch: {len(tr_cache['labels'])} != {len(df_tr)}"
    assert len(va_cache["labels"]) == len(df_va), f"Val len mismatch: {len(va_cache['labels'])} != {len(df_va)}"
    assert len(te_cache["labels"]) == len(df_te), f"Test len mismatch: {len(te_cache['labels'])} != {len(df_te)}"
    assert np.allclose(tr_cache["labels"], df_tr["log2fc"].to_numpy(dtype=np.float32), atol=1e-5)
    assert np.allclose(va_cache["labels"], df_va["log2fc"].to_numpy(dtype=np.float32), atol=1e-5)
    assert np.allclose(te_cache["labels"], df_te["log2fc"].to_numpy(dtype=np.float32), atol=1e-5)
    assert len(pred_mb_v4) == len(df_te)
    assert all(len(v) == len(df_te) for v in track1_preds.values())
    print(
        f"[Stage 2 Finalize] Verified exact lengths & label alignment: "
        f"train={len(df_tr):,}, val={len(df_va):,}, test={len(df_te):,}",
        flush=True,
    )

    _atomic_torch_save(tr_cache, cache_dir / "stage2_agarwal_train_csr.pt")
    _atomic_torch_save(va_cache, cache_dir / "stage2_agarwal_val_csr.pt")
    _atomic_torch_save(te_cache, cache_dir / "stage2_mcgeary_test_csr.pt")

    print("[Stage 2 Finalize] Aligning TargetScan 8.0 from merged miRBind2-3UTR V4 predictions...", flush=True)
    ts_weighted, ts_context, is_ts_aligned, align_stats = align_targetscan_from_v4(
        df_test=df_te,
        preds_v4=pred_mb_v4,
        v4_val_pearson=v4_val_pearson,
    )
    is_canonical = is_ts_aligned & (np.abs(np.nan_to_num(ts_weighted, nan=0.0)) > 1e-8)
    is_non_canonical = is_ts_aligned & (~is_canonical)
    print(
        f"[Stage 2 Finalize] Cohort counts: full={len(df_te):,}, ts_aligned={int(is_ts_aligned.sum()):,}, "
        f"canonical={int(is_canonical.sum()):,}, non_canonical={int(is_non_canonical.sum()):,}, "
        f"utr_disjoint={int(is_utr_disj.sum()):,}",
        flush=True,
    )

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
    print(f"[Stage 2 Finalize] Checkpoint manifest written: {ckpt_manifest_path}", flush=True)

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
    print(f"[Stage 2 Finalize] Saved {parquet_path} shape={preds_df.shape}", flush=True)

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
        if len(y_sub) >= 2:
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

    per_mirna_payload: dict[str, dict] = {}
    for mir_name, grp in preds_df.groupby("miRNA", sort=False):
        idx = grp.index.to_numpy(dtype=np.int64)
        if len(idx) < 2:
            continue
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
        print(f"[Stage 2 Finalize] Leakage check passed: {leak_summary}", flush=True)

    print(
        f"[Stage 2 Finalize] DONE in {time.monotonic() - t_start:.1f}s. "
        f"GeoTarget_3UTR full r={cohorts_json['full']['GeoTarget_3UTR']['pearson_r']:.4f}, "
        f"ts_aligned r={cohorts_json['ts_aligned']['GeoTarget_3UTR']['pearson_r']:.4f}, "
        f"utr_disjoint r={cohorts_json['utr_disjoint']['GeoTarget_3UTR']['pearson_r']:.4f}",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Distributed CPU execution for unified_cleanroom Stage 2.")
    parser.add_argument("--mode", choices=["prep", "shard", "finalize"], required=True)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--n-train-shards", type=int, default=6)
    parser.add_argument("--n-test-shards", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=56)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force-recompute", action="store_true")
    args = parser.parse_args()

    if args.mode == "prep":
        return run_prep(args)
    if args.mode == "shard":
        return run_shard(args)
    return run_finalize(args)


if __name__ == "__main__":
    raise SystemExit(main())
