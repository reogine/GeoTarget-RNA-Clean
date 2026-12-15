#!/usr/bin/env python3
"""Parallel sharded CPU encoding of Stage-2 Agarwal train/val + McGeary test CSR caches
using randomly initialized (untrained) NoGraphModel + DuplexOnlyModel weights (seed=999).
Runs in ~5 minutes across 12 compute nodes, then merges into cached CSR files for instant 3-seed training.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.data.stage2_dataset import load_dynamic_bayes_shift, unpack_stem_bits
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, NoGraphModel
from unified_cleanroom.train.trainer_stage1 import set_seed

ART_DIR = ROOT / "unified_cleanroom" / "data" / "artifacts"
OUT_DIR = ROOT / "peer_review_revisions" / "outputs" / "r3_diag_parts" / "rand_s1_cache"

SPLITS = [
    ("train", ART_DIR / "stage2_agarwal_train_csr_vienna.pt"),
    ("val", ART_DIR / "stage2_agarwal_val_csr_vienna.pt"),
    ("test", ART_DIR / "stage2_mcgeary_test_csr_vienna.pt"),
]


def encode_shard(shard_id: int, num_shards: int) -> None:
    t0 = time.monotonic()
    torch.set_num_threads(max(1, min(48, os.cpu_count() or 32)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(999)
    ng_rand = NoGraphModel(physics_dim=6, dropout=0.25, aux_phys_dim=30).eval()
    dp_rand = DuplexOnlyModel(dropout=0.25).eval()
    for p in list(ng_rand.parameters()) + list(dp_rand.parameters()):
        p.requires_grad_(False)
    _, bayes_shift = load_dynamic_bayes_shift()

    for sname, vpath in SPLITS:
        shard_p = OUT_DIR / f"{sname}_shard{shard_id:02d}_of_{num_shards:02d}.npz"
        if shard_p.exists():
            print(f"[RandEnc {sname} s{shard_id}] Already exists; skipping.", flush=True)
            continue
        pre = torch.load(vpath, map_location="cpu", weights_only=False)
        total_win = int(pre["offsets"][-1])
        w0 = (total_win * shard_id) // num_shards
        w1 = (total_win * (shard_id + 1)) // num_shards
        nw = w1 - w0
        all_t = pre["t_tok"][w0:w1]
        all_m = pre["m_tok"][w0:w1]
        all_sb = pre["stem_bits"][w0:w1]
        w_meta = pre["win_local_meta"][w0:w1]
        del pre

        emb_f16 = np.empty((nw, 256), dtype=np.float16)
        aux_f16 = np.empty((nw, 10), dtype=np.float16)
        bs = 2048
        t_s = time.monotonic()
        with torch.no_grad():
            for s in range(0, nw, bs):
                e = min(nw, s + bs)
                stem_np = unpack_stem_bits(all_sb[s:e])
                open_frac = 1.0 - stem_np.mean(axis=1)
                t_b = torch.from_numpy(all_t[s:e]).to(torch.long)
                m_b = torch.from_numpy(all_m[s:e]).to(torch.long)
                st_b = torch.from_numpy(stem_np).to(torch.float32)

                d_emb_np = ng_rand.encode_duplex(t_b, m_b, st_b).numpy()
                z_np = dp_rand(t_b, m_b, st_b).numpy()
                p_bayes = 1.0 / (1.0 + np.exp(-(z_np - bayes_shift)))
                neg_log_surv = -np.log(1.0 - np.clip(p_bayes, 1e-6, 1.0 - 1e-6))

                emb_f16[s:e] = d_emb_np.astype(np.float16)
                aux_f16[s:e] = np.column_stack([
                    z_np, p_bayes, neg_log_surv,
                    w_meta[s:e, 0], w_meta[s:e, 1], w_meta[s:e, 2], w_meta[s:e, 3],
                    open_frac, w_meta[s:e, 4], w_meta[s:e, 5],
                ]).astype(np.float16)
        tmp = OUT_DIR / f"{sname}_shard{shard_id:02d}_of_{num_shards:02d}_tmp.npz"
        np.savez(tmp, emb_f16=emb_f16, aux_f16=aux_f16, w0=w0, w1=w1)
        tmp.replace(shard_p)
        print(f"[RandEnc {sname} s{shard_id}/{num_shards}] Encoded {nw:,} wins in {time.monotonic()-t_s:.1f}s", flush=True)
    print(f"[DONE RandEnc shard {shard_id}] Total {time.monotonic()-t0:.1f}s", flush=True)


def merge_shards(num_shards: int) -> None:
    t0 = time.monotonic()
    for sname, vpath in SPLITS:
        out_pt = OUT_DIR / f"rand_s1_{sname}_csr.pt"
        if out_pt.exists():
            print(f"[Merge {sname}] Already exists -> {out_pt}", flush=True)
            continue
        pre = torch.load(vpath, map_location="cpu", weights_only=False)
        offsets = pre["offsets"]
        total_win = int(offsets[-1])
        global_feats = pre["global_feats"].copy()
        labels = pre["labels"]
        del pre

        emb_f16 = np.empty((total_win, 256), dtype=np.float16)
        aux_f16 = np.empty((total_win, 10), dtype=np.float16)
        for sid in range(num_shards):
            z = np.load(OUT_DIR / f"{sname}_shard{sid:02d}_of_{num_shards:02d}.npz")
            w0, w1 = int(z["w0"]), int(z["w1"])
            emb_f16[w0:w1] = z["emb_f16"]
            aux_f16[w0:w1] = z["aux_f16"]
        neg_log_surv_all = aux_f16[:, 2].astype(np.float32)
        for i in range(len(offsets) - 1):
            s, e = int(offsets[i]), int(offsets[i + 1])
            global_feats[i, 2] = float(neg_log_surv_all[s:e].sum())
        tmp_pt = out_pt.with_suffix(".pt.tmp")
        torch.save(
            {"offsets": offsets, "emb_f16": emb_f16, "aux_f16": aux_f16, "global_feats": global_feats, "labels": labels},
            tmp_pt,
            pickle_protocol=4,
        )
        tmp_pt.replace(out_pt)
        print(f"[Merge {sname}] Built {out_pt} ({total_win:,} wins)", flush=True)
    print(f"[DONE Merge] Finished in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["shard", "merge"], required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=12)
    args = ap.parse_args()
    if args.mode == "shard":
        encode_shard(args.shard_id, args.num_shards)
    else:
        merge_shards(args.num_shards)


if __name__ == "__main__":
    main()
