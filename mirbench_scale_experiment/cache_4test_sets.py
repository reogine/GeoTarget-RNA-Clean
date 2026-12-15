#!/usr/bin/env python3
"""Sharded ViennaRNA + sequence cache builder for AGO2_eCLIP_Manakov2022_test (N=324,171)
and AGO2_CLASH_Hejret2023_test (N=1,018)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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

from unified_cleanroom.data.features import encode_sequences_and_fixed_extra_8d, normalize_rna
from mirbench_scale_experiment.prep_and_shard import _extract_row_vienna

EXP_DIR = ROOT / "mirbench_scale_experiment"
CACHE_DIR = EXP_DIR / "cache"
TEST_SHARD_DIR = CACHE_DIR / "test4_shards"
MANAKOV_TEST_TSV = Path("~/.miRBench/datasets/20540907/AGO2_eCLIP_Manakov2022/test/dataset.tsv")
HEJRET_TEST_TSV = Path("~/.miRBench/datasets/20540907/AGO2_CLASH_Hejret2023/test/dataset.tsv")


def _load_combined_tests() -> pd.DataFrame:
    df_mt = pd.read_csv(MANAKOV_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "noncodingRNA_name", "label", "gene_cluster_ID"])
    df_mt["dataset"] = "Manakov2022_test"
    df_hj = pd.read_csv(HEJRET_TEST_TSV, sep="\t", usecols=["gene", "noncodingRNA", "noncodingRNA_name", "label", "gene_cluster_ID"])
    df_hj["dataset"] = "Hejret2023_test"
    return pd.concat([df_mt, df_hj], ignore_index=True)


def run_shard(shard_id: int, num_shards: int, workers: int) -> None:
    TEST_SHARD_DIR.mkdir(parents=True, exist_ok=True)
    out_pt = TEST_SHARD_DIR / f"tshard_{shard_id:02d}_of_{num_shards:02d}.pt"
    if out_pt.exists() and out_pt.stat().st_size > 1024:
        return
    df = _load_combined_tests()
    bounds = np.linspace(0, len(df), num_shards + 1, dtype=np.int64)
    sub = df.iloc[int(bounds[shard_id]):int(bounds[shard_id + 1])]
    genes, mirnas = sub["gene"].astype(str).tolist(), sub["noncodingRNA"].astype(str).tolist()
    t_tok, m_tok, extra_8d = encode_sequences_and_fixed_extra_8d(genes, mirnas)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_extract_row_vienna, list(zip(genes, mirnas)), chunksize=256))
    stems = np.stack([r[0] for r in res]).astype(np.uint8)
    p6 = np.stack([r[1] for r in res]).astype(np.float32)
    p30 = np.concatenate([np.stack([r[2] for r in res]).astype(np.float32), extra_8d.numpy()], axis=1).astype(np.float32)
    tmp = out_pt.with_suffix(".tmp.pt")
    torch.save(
        {
            "is_hejret": torch.from_numpy(sub["dataset"].to_numpy() == "Hejret2023_test"),
            "t_tok": t_tok,
            "m_tok": m_tok,
            "stem_mask": torch.from_numpy(stems),
            "physics_6": torch.from_numpy(p6),
            "physics_30_fixed": torch.from_numpy(p30),
            "y": torch.from_numpy(sub["label"].to_numpy(dtype=np.float32)),
        },
        tmp,
    )
    tmp.replace(out_pt)


def run_merge(num_shards: int) -> None:
    keys = ("t_tok", "m_tok", "stem_mask", "physics_6", "physics_30_fixed", "y")
    mt_b, hj_b = {k: [] for k in keys}, {k: [] for k in keys}
    for i in range(num_shards):
        d = torch.load(TEST_SHARD_DIR / f"tshard_{i:02d}_of_{num_shards:02d}.pt", map_location="cpu", weights_only=False)
        hm = d["is_hejret"].bool()
        for k in keys:
            mt_b[k].append(d[k][~hm])
            hj_b[k].append(d[k][hm])
    mt_flat = {k: torch.cat(v, dim=0).contiguous() for k, v in mt_b.items()}
    hj_flat = {k: torch.cat(v, dim=0).contiguous() for k, v in hj_b.items()}
    audit = json.loads((EXP_DIR / "outputs" / "test4_overlap_audit.json").read_text())
    out_cache = CACHE_DIR / "mirbench_extra2_tests_flat_cache.pt"
    tmp = out_cache.with_suffix(".tmp.pt")
    torch.save({"manakov_test_flat": mt_flat, "hejret_test_flat": hj_flat, "overlap_audit": audit}, tmp)
    tmp.replace(out_cache)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["shard", "merge"], required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=16)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    run_shard(a.shard_id, a.num_shards, a.workers) if a.mode == "shard" else run_merge(a.num_shards)
