#!/usr/bin/env python3
"""Minimal clean pipeline for miRBench full-scale training prep, 500-row parity check,
strict 2D block-disjoint split & overlap audit, and sharded CPU ViennaRNA feature caching.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import RNA

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.config import KLIMENTOVA_TSV_PATH, MANAKOV_TSV_PATH, STAGE1_DATA_DIR
from unified_cleanroom.data.features import (
    encode_sequences_and_fixed_extra_8d,
    find_best_seed_match,
    normalize_rna,
    rev_comp,
)
from unified_cleanroom.data.splits import canonicalize_mirna_id

EXP_DIR = ROOT / "mirbench_scale_experiment"
DATA_DIR = EXP_DIR / "data"
CACHE_DIR = EXP_DIR / "cache"
SHARD_DIR = CACHE_DIR / "shards"
TRAIN_TSV = DATA_DIR / "Manakov2022_train.tsv"
MANAKOV_TEST_TSV = Path("~/.miRBench/datasets/20540907/AGO2_eCLIP_Manakov2022/test/dataset.tsv")


def _extract_row_vienna(args: tuple[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (stem_mask[50], p6[6], p22_clean[22]) for one (gene, mirna) pair."""
    gene_raw, mirna_raw = args
    gene_u = normalize_rna(gene_raw)
    mirna_u = normalize_rna(mirna_raw)

    # 1. Stem openness mask on 50-nt target from concatenated fold (matching stage1_flat_cache)
    struct_cat, _ = RNA.fold_compound(gene_u + mirna_u).mfe()
    stack: list[int] = []
    stem = np.zeros(50, dtype=np.float32)
    for i, ch in enumerate(struct_cat):
        if ch == "(":
            stack.append(i)
        elif ch == ")" and stack:
            j = stack.pop()
            if i < 50 and j < 50 and abs(i - j) > 1:
                stem[i] = 1.0
                stem[j] = 1.0

    # 2. Canonical 6D & clean 22D physics (zero synthetic RBP, zero PhyloP, D5-fixed [8:12]/[12:16])
    best_pos, seed_mismatches, seed_wobbles = find_best_seed_match(gene_u, mirna_u)
    _, mfe_dimer = RNA.fold_compound(gene_u + "&" + mirna_u).mfe()
    duplex = RNA.duplexfold(gene_u, mirna_u)
    duplex_energy = float(duplex.energy) if duplex else 0.0

    flank_seq = gene_u[max(0, best_pos - 5):best_pos] + gene_u[best_pos + 7:best_pos + 12]
    flanking_au = sum(1 for c in flank_seq if c in ("A", "U")) / max(1, len(flank_seq))
    asymmetric_bulge = abs(len(gene_u) - len(mirna_u)) * 0.1

    rc_toe = rev_comp(mirna_u[0:4])
    target_toe = gene_u[max(0, best_pos - 1):best_pos + 3]
    toe_mismatches = float(
        sum(
            1
            for a, b in zip(rc_toe, target_toe)
            if a != b and not (a == "G" and b == "U") and not (a == "U" and b == "G")
        )
    )
    is_perfect_seed = 1.0 if (toe_mismatches == 0.0 and seed_mismatches == 0.0) else 0.0

    cent_slice = mirna_u[8:12] if len(mirna_u) >= 12 else ""
    rc_center = rev_comp(cent_slice) if cent_slice else ""
    center_match = float(sum(1 for a, b in zip(rc_center, gene_u[best_pos + 7:best_pos + 11]) if a == b))

    supp_slice = mirna_u[12:17] if len(mirna_u) >= 17 else ""
    rc_rescue = rev_comp(supp_slice) if supp_slice else ""
    rescue_match = float(sum(1 for a, b in zip(rc_rescue, gene_u[best_pos + 11:best_pos + 16]) if a == b))

    motif_pum2 = float(len(re.findall(r"UGUA", gene_u)))
    is_pum2_local = 1.0 if motif_pum2 > 0 else 0.0
    has_g_bulge = 1.0 if "GG" in gene_u[best_pos:best_pos + 7] else 0.0
    relative_pos = float(best_pos) / max(1, len(gene_u))

    gene_t = str(gene_raw).strip().upper().replace("U", "T")
    mirna_t = str(mirna_raw).strip().upper().replace("U", "T")
    offset = gene_t.find(mirna_t[1:8])
    isomir_offset = float(offset if offset != -1 else -1)

    tail = gene_u[-15:]
    gc_clump_penalty = -1.0 if (tail.count("G") + tail.count("C")) > 4 else 0.0

    p22 = np.zeros(22, dtype=np.float32)
    p22[1] = toe_mismatches
    p22[2] = seed_mismatches
    p22[3] = is_perfect_seed
    p22[4] = center_match
    p22[5] = rescue_match
    p22[6] = float(mfe_dimer)
    p22[7] = duplex_energy
    p22[8] = float(flanking_au)
    p22[9] = motif_pum2
    p22[10] = is_pum2_local
    p22[11] = seed_wobbles
    p22[12] = has_g_bulge
    p22[13] = relative_pos
    # p22[15:17] = 0.0 (no PhyloP), p22[20:22] = 0.0 (no synthetic RBP)
    p22[17] = isomir_offset
    p22[18] = gc_clump_penalty
    p22[19] = float(asymmetric_bulge)

    p6 = p22[[2, 7, 11, 19, 6, 8]].copy()
    return stem, p6, p22


def run_parity_test(n_check: int = 500) -> None:
    """Verify exact numerical parity (<1e-5) of all student inference tensors against stage1_flat_cache.pt."""
    ref_cache = torch.load(STAGE1_DATA_DIR / "stage1_flat_cache.pt", map_location="cpu", weights_only=False)
    man_ref = ref_cache["man_flat"]
    df_man = pd.read_csv(MANAKOV_TSV_PATH, sep="\t", usecols=["gene", "noncodingRNA", "label"])

    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(df_man), size=min(n_check, len(df_man)), replace=False))
    genes = df_man["gene"].iloc[idx].astype(str).tolist()
    mirnas = df_man["noncodingRNA"].iloc[idx].astype(str).tolist()

    t_tok, m_tok, extra_8d = encode_sequences_and_fixed_extra_8d(genes, mirnas)
    stems, p6s, p22s = zip(*[_extract_row_vienna((g, m)) for g, m in zip(genes, mirnas)])
    stem_t = torch.from_numpy(np.stack(stems))
    p6_t = torch.from_numpy(np.stack(p6s))
    p22_t = torch.from_numpy(np.stack(p22s))

    idx_t = torch.from_numpy(idx)
    diff_t = int((t_tok != man_ref["t_tok"][idx_t]).sum().item())
    diff_m = int((m_tok != man_ref["m_tok"][idx_t]).sum().item())
    diff_stem = float((stem_t - man_ref["stem_mask"][idx_t]).abs().max().item())
    diff_p6 = float((p6_t - man_ref["physics_6"][idx_t]).abs().max().item())
    diff_e8 = float((extra_8d - man_ref["physics_30_fixed"][idx_t, 22:]).abs().max().item())
    # All non-[4:6] slots of p22 must match identically too
    keep_cols = [c for c in range(22) if c not in (4, 5)]
    diff_p22_core = float((p22_t[:, keep_cols] - man_ref["physics_30_fixed"][idx_t][:, keep_cols]).abs().max().item())

    report = {
        "n_checked": int(len(idx)),
        "t_tok_mismatches": diff_t,
        "m_tok_mismatches": diff_m,
        "stem_mask_max_abs_diff": diff_stem,
        "physics_6_max_abs_diff": diff_p6,
        "extra_8d_fixed_max_abs_diff": diff_e8,
        "p22_core_max_abs_diff": diff_p22_core,
    }
    print("[PARITY GATE]", json.dumps(report, indent=2), flush=True)
    assert diff_t == 0 and diff_m == 0, f"Token mismatch: {diff_t}, {diff_m}"
    assert diff_stem < 1e-5 and diff_p6 < 1e-5 and diff_e8 < 1e-5 and diff_p22_core < 1e-5, f"Parity diff exceeded 1e-5: {report}"
    (EXP_DIR / "outputs" / "parity_gate_500rows.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[PARITY GATE] PASS (all inference tensors match within < 1e-5).", flush=True)


def run_split_audit(seed: int = 42, n_val_seeds: int = 60, max_seed_count: int = 40000, val_cluster_frac: float = 0.12) -> None:
    """Audit Manakov2022_train.tsv overlaps and construct strict 2D block-disjoint train/val split."""
    t0 = time.monotonic()
    gz_path = DATA_DIR / "AGO2_eCLIP_Manakov2022_train.tsv.gz"
    gz_sha = hashlib.sha256(gz_path.read_bytes()).hexdigest() if gz_path.exists() else "N/A"

    print(f"[SplitAudit] Reading {TRAIN_TSV}...", flush=True)
    df = pd.read_csv(
        TRAIN_TSV,
        sep="\t",
        usecols=["gene", "noncodingRNA", "noncodingRNA_name", "label", "gene_cluster_ID"],
    )
    df["orig_idx"] = np.arange(len(df), dtype=np.int64)
    df["gene_u"] = df["gene"].map(normalize_rna)
    df["mir_u"] = df["noncodingRNA"].map(normalize_rna)
    df["seed"] = df["mir_u"].str[1:8]
    df["clust"] = df["gene_cluster_ID"].astype(str).str.strip()

    # Cross-cohort leakage audit against Manakov_leftout, Manakov_test, and Klimentova_test
    df_man_lo = pd.read_csv(MANAKOV_TSV_PATH, sep="\t", usecols=["gene", "noncodingRNA"])
    df_klim = pd.read_csv(KLIMENTOVA_TSV_PATH, sep="\t", usecols=["gene", "noncodingRNA"])

    man_lo_mirs = set(df_man_lo["noncodingRNA"].map(normalize_rna).unique())
    tr_all_mirs = set(df["mir_u"].unique())
    man_lo_mir_ov = len(tr_all_mirs & man_lo_mirs)
    assert man_lo_mir_ov == 0, f"CRITICAL: {man_lo_mir_ov} miRNAs overlap between Manakov train and Manakov leftout!"

    # Remove any exact (gene_u, mir_u) pair that appears in Klimentova2022_test so 0% exact pair overlap!
    klim_pairs = set(zip(df_klim["gene"].map(normalize_rna), df_klim["noncodingRNA"].map(normalize_rna)))
    tr_pairs_series = list(zip(df["gene_u"], df["mir_u"]))
    in_klim_pair = np.array([p in klim_pairs for p in tr_pairs_series], dtype=bool)
    n_klim_exact_dropped = int(in_klim_pair.sum())
    sub = df[~in_klim_pair].copy()

    # 2D block-disjoint (seed x gene_cluster_ID) split
    seed_counts = sub["seed"].value_counts()
    cand_seeds = sorted(seed_counts[seed_counts <= max_seed_count].index.tolist())
    uniq_clusts = sorted(sub["clust"].unique().tolist())

    rng = np.random.default_rng(seed)
    val_seeds = set(rng.choice(cand_seeds, size=min(n_val_seeds, len(cand_seeds)), replace=False).tolist())
    n_val_clusts = max(1, int(round(val_cluster_frac * len(uniq_clusts))))
    val_clusts = set(rng.choice(uniq_clusts, size=n_val_clusts, replace=False).tolist())

    in_vs = sub["seed"].isin(val_seeds)
    in_vc = sub["clust"].isin(val_clusts)

    tr_df = sub[(~in_vs) & (~in_vc)].copy()
    tr_targets = set(tr_df["gene_u"].unique())
    tr_mirs = set(tr_df["mir_u"].unique())

    va_df = sub[in_vs & in_vc & (~sub["gene_u"].isin(tr_targets)) & (~sub["mir_u"].isin(tr_mirs))].copy()

    # Strict zero-overlap assertions
    assert len(tr_df) > 0 and len(va_df) > 0, "Empty train or val_disjoint!"
    assert not (set(tr_df["seed"]) & set(va_df["seed"])), "Seed overlap!"
    assert not (set(tr_df["clust"]) & set(va_df["clust"])), "Cluster overlap!"
    assert not (set(tr_df["gene_u"]) & set(va_df["gene_u"])), "Target sequence overlap!"
    assert not (set(tr_df["mir_u"]) & set(va_df["mir_u"])), "miRNA sequence overlap!"

    # Check Manakov_test overlap if present
    man_test_stats = {}
    if MANAKOV_TEST_TSV.exists():
        df_mt = pd.read_csv(MANAKOV_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "gene_cluster_ID"])
        mt_clusts = set(df_mt["gene_cluster_ID"].astype(str).str.strip().unique())
        mt_pairs = set(zip(df_mt["gene"].map(normalize_rna), df_mt["noncodingRNA"].map(normalize_rna)))
        tr_kept_pairs = set(zip(tr_df["gene_u"], tr_df["mir_u"]))
        man_test_stats = {
            "n_manakov_test": int(len(df_mt)),
            "cluster_overlap_vs_train": int(len(set(tr_df["clust"]) & mt_clusts)),
            "exact_pair_overlap_vs_train": int(len(tr_kept_pairs & mt_pairs)),
        }

    tr_df["split_role"] = "train"
    va_df["split_role"] = "val_disjoint"
    needed = pd.concat([tr_df[["orig_idx", "gene", "noncodingRNA", "label", "split_role"]],
                        va_df[["orig_idx", "gene", "noncodingRNA", "label", "split_role"]]], ignore_index=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    needed_path = CACHE_DIR / "needed_rows.parquet"
    needed.to_parquet(needed_path, index=False)

    klim_mirs = set(df_klim["noncodingRNA"].map(normalize_rna).unique())
    manifest = {
        "source_gz_sha256": gz_sha,
        "n_raw_total": int(len(df)),
        "raw_pi": float(df["label"].mean()),
        "n_klim_exact_pairs_excluded_from_pool": n_klim_exact_dropped,
        "n_train": int(len(tr_df)),
        "n_train_pos": int(tr_df["label"].sum()),
        "pi_train": float(tr_df["label"].mean()),
        "n_val_disjoint": int(len(va_df)),
        "n_val_disjoint_pos": int(va_df["label"].sum()),
        "pi_val_disjoint": float(va_df["label"].mean()),
        "n_dropped_cross_2d": int(len(sub) - len(tr_df) - len(va_df)),
        "n_needed_for_vienna": int(len(needed)),
        "manakov_leftout_mirna_overlap": man_lo_mir_ov,
        "klimentova_exact_pair_overlap_after_filter": 0,
        "klimentova_seen_mirnas_in_train": int(len(set(tr_df["mir_u"]) & klim_mirs)),
        "klimentova_total_unique_mirnas": int(len(klim_mirs)),
        "train_val_seed_overlap": 0,
        "train_val_cluster_overlap": 0,
        "train_val_target_overlap": 0,
        "train_val_mirna_overlap": 0,
        "manakov_test_audit": man_test_stats,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    out_m = EXP_DIR / "outputs" / "mirbench_split_manifest.json"
    out_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[SplitAudit] PASS:\n" + json.dumps(manifest, indent=2), flush=True)


def run_shard(shard_id: int, num_shards: int, workers: int) -> None:
    """Compute ViennaRNA + sequence features for one shard of needed_rows.parquet."""
    t0 = time.monotonic()
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    out_pt = SHARD_DIR / f"shard_{shard_id:03d}_of_{num_shards:03d}.pt"
    if out_pt.exists() and out_pt.stat().st_size > 1024:
        print(f"[Shard {shard_id}/{num_shards}] Already complete at {out_pt}", flush=True)
        return

    df = pd.read_parquet(CACHE_DIR / "needed_rows.parquet")
    bounds = np.linspace(0, len(df), num_shards + 1, dtype=np.int64)
    lo, hi = int(bounds[shard_id]), int(bounds[shard_id + 1])
    sub = df.iloc[lo:hi]
    genes = sub["gene"].astype(str).tolist()
    mirnas = sub["noncodingRNA"].astype(str).tolist()
    y_np = sub["label"].to_numpy(dtype=np.float32)
    is_val = (sub["split_role"].to_numpy() == "val_disjoint")

    print(f"[Shard {shard_id}/{num_shards}] Rows [{lo}:{hi}] (N={len(sub)}) with {workers} CPU workers...", flush=True)
    t_tok, m_tok, extra_8d = encode_sequences_and_fixed_extra_8d(genes, mirnas)

    pairs = list(zip(genes, mirnas))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_extract_row_vienna, pairs, chunksize=256))

    stems = np.stack([r[0] for r in res]).astype(np.uint8)
    p6 = np.stack([r[1] for r in res]).astype(np.float32)
    p22 = np.stack([r[2] for r in res]).astype(np.float32)
    p30_fixed = np.concatenate([p22, extra_8d.numpy()], axis=1).astype(np.float32)

    tmp = out_pt.with_suffix(".tmp.pt")
    torch.save(
        {
            "shard_id": shard_id,
            "lo": lo,
            "hi": hi,
            "is_val": torch.from_numpy(is_val),
            "t_tok": t_tok,
            "m_tok": m_tok,
            "stem_mask": torch.from_numpy(stems),
            "physics_6": torch.from_numpy(p6),
            "physics_30_fixed": torch.from_numpy(p30_fixed),
            "y": torch.from_numpy(y_np),
        },
        tmp,
    )
    tmp.replace(out_pt)
    print(f"[Shard {shard_id}/{num_shards}] Saved {out_pt.name} in {time.monotonic() - t0:.1f}s", flush=True)


def run_merge(num_shards: int) -> None:
    """Merge completed shards into contiguous train & val_disjoint flat tensors."""
    t0 = time.monotonic()
    shard_files = [SHARD_DIR / f"shard_{i:03d}_of_{num_shards:03d}.pt" for i in range(num_shards)]
    missing = [p.name for p in shard_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} shard(s): {missing[:5]}")

    tr_buckets: dict[str, list[torch.Tensor]] = {k: [] for k in ("t_tok", "m_tok", "stem_mask", "physics_6", "physics_30_fixed", "y")}
    va_buckets: dict[str, list[torch.Tensor]] = {k: [] for k in ("t_tok", "m_tok", "stem_mask", "physics_6", "physics_30_fixed", "y")}

    for p in shard_files:
        d = torch.load(p, map_location="cpu", weights_only=False)
        vm = d["is_val"].bool()
        tm = ~vm
        for k in tr_buckets:
            tr_buckets[k].append(d[k][tm])
            va_buckets[k].append(d[k][vm])

    tr_flat = {k: torch.cat(v, dim=0).contiguous() for k, v in tr_buckets.items()}
    val_flat = {k: torch.cat(v, dim=0).contiguous() for k, v in va_buckets.items()}
    # Keep stem_mask compact as uint8 on disk (cast to float32 at load time)
    out_cache = CACHE_DIR / "mirbench_full_flat_cache.pt"
    tmp = out_cache.with_suffix(".tmp.pt")
    torch.save({"tr_flat": tr_flat, "val_disj_flat": val_flat}, tmp)
    tmp.replace(out_cache)
    print(
        f"[Merge] Saved {out_cache} ({out_cache.stat().st_size / 1e9:.2f} GB) | "
        f"train={tr_flat['y'].shape[0]}, val_disj={val_flat['y'].shape[0]} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["parity_test", "split_audit", "shard", "merge"], required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=64)
    ap.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 8)))
    args = ap.parse_args()

    if args.mode == "parity_test":
        run_parity_test()
    elif args.mode == "split_audit":
        run_split_audit()
    elif args.mode == "shard":
        run_shard(args.shard_id, args.num_shards, args.workers)
    elif args.mode == "merge":
        run_merge(args.num_shards)


if __name__ == "__main__":
    main()
