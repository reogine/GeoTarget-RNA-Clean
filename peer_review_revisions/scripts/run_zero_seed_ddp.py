#!/usr/bin/env python3
"""8-Node DDP + Sharded Stage-2 Re-encoding Accelerator for Zero-Test-Seed Stage-1 -> Stage-2 Control.
1. Purges 100% of rows in Stage-1 v26 sharing ANY 7mer-m8 or 6mer seed with all 7 McGeary2019 test miRNAs.
2. Trains Stage-1 Teacher30D (4 ep), LUPI Student6D (4 ep), and DuplexOnly (4 ep) via 8-node DDP (global_bs=512).
3. Shards Stage-2 window re-encoding across all 8 ranks (8x speedup).
4. Trains the 3 Stage-2 GeoTarget3UTRRepressionNet seeds (42, 43, 44) simultaneously on Ranks 0, 1, 2 (3x speedup).
5. Rank 0 aggregates 3-seed predictions and writes peer_review_revisions/outputs/stage2_zero_test_seed_control.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.config import (
    STAGE1_DATA_DIR, STAGE1_DROPOUT, STAGE1_EMA_DECAY, STAGE1_ETA_MIN, STAGE1_LR, STAGE1_WEIGHT_DECAY,
    compute_bayes_params,
)
from unified_cleanroom.data.features import normalize_rna
from unified_cleanroom.data.stage2_dataset import CSRUTRDataset, make_csr_collate_fn, unpack_stem_bits
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, ModelEMA, NoGraphModel
from unified_cleanroom.models.geotarget_stage2 import GeoTarget3UTRRepressionNet, Stage2WindowEncoder
from unified_cleanroom.train.losses import TriLevelLUPILoss
from unified_cleanroom.train.trainer_stage1 import _atomic_save_state_dict, eval_flat_model, set_seed

OUT_DIR = ROOT / "peer_review_revisions" / "outputs"
ART_DIR = ROOT / "unified_cleanroom" / "data" / "artifacts"
ZERO_CKPT_DIR = OUT_DIR / "zero_seed_checkpoints"
SHARD_TMP_DIR = ZERO_CKPT_DIR / "s2_shards"

MCGEARY_7_MIRNAS_DNA = {
    "hsa-miR-16-5p": "TAGCAGCACGTAAATATTGGCG",
    "hsa-miR-106b-5p": "TAAAGTGCTGACAGTGCAGAT",
    "hsa-miR-200a-3p": "TAACACTGTCTGGTAACGATGT",
    "hsa-miR-200b-3p": "TAATACTGCCTGGTAATGATGA",
    "hsa-miR-215-5p": "ATGACCTATGAATTGACAGAC",
    "hsa-let-7c-5p": "TGAGGTAGTAGGTTGTATGGTT",
    "hsa-miR-103a-3p": "AGCAGCATTGTACAGGGCTATGA",
}


def _reencode_vienna_sharded(tag: str, vienna_pt: Path, encoder: Stage2WindowEncoder, bayes_shift: float, rank: int, world_size: int) -> dict:
    pre = torch.load(vienna_pt, map_location="cpu", weights_only=False)
    offsets = pre["offsets"]
    all_t, all_m, meta, stem_bits = pre["t_tok"], pre["m_tok"], pre["win_local_meta"], pre["stem_bits"]
    g_feats, labels = pre["global_feats"].copy(), pre["labels"]
    total_win = int(offsets[-1])
    n_pairs = len(offsets) - 1

    per_rank = (total_win + world_size - 1) // world_size
    r_start = min(total_win, rank * per_rank)
    r_end = min(total_win, (rank + 1) * per_rank)
    n_loc = r_end - r_start

    shard_path = SHARD_TMP_DIR / f"{tag}_rank{rank}.npz"
    if not shard_path.exists():
        emb_loc = np.empty((n_loc, 256), dtype=np.float16)
        aux_loc = np.empty((n_loc, 10), dtype=np.float16)
        bs = 2048
        for s in range(0, n_loc, bs):
            e = min(n_loc, s + bs)
            gs, ge = r_start + s, r_start + e
            stem_np = unpack_stem_bits(stem_bits[gs:ge])
            open_f = 1.0 - stem_np.mean(axis=1)
            d_emb, z_np = encoder.encode_batch(
                torch.from_numpy(all_t[gs:ge]),
                torch.from_numpy(all_m[gs:ge]),
                torch.from_numpy(stem_np),
            )
            pb = 1.0 / (1.0 + np.exp(-(z_np - bayes_shift)))
            nls = -np.log(1.0 - np.clip(pb, 1e-6, 1.0 - 1e-6))
            emb_loc[s:e] = d_emb.astype(np.float16)
            aux_loc[s:e] = np.column_stack(
                [z_np, pb, nls, meta[gs:ge, 0], meta[gs:ge, 1], meta[gs:ge, 2], meta[gs:ge, 3], open_f, meta[gs:ge, 4], meta[gs:ge, 5]]
            ).astype(np.float16)

        SHARD_TMP_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(shard_path, emb=emb_loc, aux=aux_loc)
    dist.barrier()

    if rank in (0, 1, 2):
        embs, auxs = [], []
        for r in range(world_size):
            z = np.load(SHARD_TMP_DIR / f"{tag}_rank{r}.npz")
            embs.append(z["emb"])
            auxs.append(z["aux"])
        emb_f16 = np.concatenate(embs, axis=0)
        aux_f16 = np.concatenate(auxs, axis=0)
        nls_all = aux_f16[:, 2].astype(np.float32)
        for i in range(n_pairs):
            g_feats[i, 2] = float(nls_all[int(offsets[i]):int(offsets[i + 1])].sum())
        return {"offsets": offsets, "emb_f16": emb_f16, "aux_f16": aux_f16, "global_feats": g_feats, "labels": labels}
    return {}


def main() -> None:
    t0_all = time.monotonic()
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "24"))
    torch.set_num_threads(threads)
    rank = int(os.environ["SLURM_PROCID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ.setdefault("MASTER_PORT", "29551")
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    ZERO_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    flat_cache = torch.load(STAGE1_DATA_DIR / "stage1_flat_cache.pt", map_location="cpu", weights_only=False)
    tr_idx = np.load(ART_DIR / "stage1_train_indices.npy")
    v26 = pd.read_csv(ROOT / "v26_massive_genomic_dataset.csv", usecols=["noncodingRNA"])
    tr_mirs = v26["noncodingRNA"].iloc[tr_idx].map(normalize_rna).to_numpy()

    forbidden_s7 = {normalize_rna(s)[1:8] for s in MCGEARY_7_MIRNAS_DNA.values()}
    forbidden_s6 = {normalize_rna(s)[1:7] for s in MCGEARY_7_MIRNAS_DNA.values()}
    keep_mask = np.array([(m[1:8] not in forbidden_s7) and (m[1:7] not in forbidden_s6) for m in tr_mirs], dtype=bool)
    n_before, n_purged, n_after = int(len(tr_mirs)), int((~keep_mask).sum()), int(keep_mask.sum())
    if rank == 0:
        print(f"[ZeroSeedDDP] World={world_size}x{threads} | Stage 1 train: {n_before:,} -> purged {n_purged:,} -> {n_after:,} kept.", flush=True)

    keep_t = torch.from_numpy(keep_mask)
    tr = flat_cache["tr_flat"]
    t_tr = tr["t_tok"][keep_t].to(torch.long).contiguous()
    m_tr = tr["m_tok"][keep_t].to(torch.long).contiguous()
    s_tr = tr["stem_mask"][keep_t].to(torch.float32).contiguous()
    p30_tr = tr["physics_30_fixed"][keep_t].to(torch.float32).contiguous()
    p6_tr = tr["physics_6"][keep_t].to(torch.float32).contiguous()
    y_tr = tr["y"][keep_t].to(torch.float32).contiguous()

    va = flat_cache["val_disj_flat"]
    val_flat = {
        "t_tok": va["t_tok"].to(torch.long),
        "m_tok": va["m_tok"].to(torch.long),
        "stem_mask": va["stem_mask"].to(torch.float32),
        "physics_6": va["physics_6"].to(torch.float32),
        "physics_30_fixed": va["physics_30_fixed"].to(torch.float32),
        "y": va["y"].to(torch.float32),
    }
    del flat_cache, tr, va

    mean_30, std_30 = p30_tr.mean(dim=0), p30_tr.std(dim=0).clamp(min=1e-6)
    mean_6, std_6 = p6_tr.mean(dim=0), p6_tr.std(dim=0).clamp(min=1e-6)
    pi_tr, bayes_shift = compute_bayes_params(y_tr.numpy(), pi_test=0.5)

    seed, epochs, global_bs = 42, 4, 512
    local_bs = global_bs // world_size
    n_tr = (y_tr.shape[0] // global_bs) * global_bs
    bce = nn.BCEWithLogitsLoss()
    lupi_fn = TriLevelLUPILoss(temperature=2.0)

    t_ckpt = ZERO_CKPT_DIR / f"zeroseed_teacher_30d_seed{seed}.pt"
    l_ckpt = ZERO_CKPT_DIR / f"zeroseed_student_lupi_6d_seed{seed}.pt"
    d_ckpt = ZERO_CKPT_DIR / f"duplex_only_seed{seed}.pt"

    # 1. Teacher 30D DDP (skip if already trained)
    best_tv, best_lv, best_dv = 0.0, 0.0, 0.0
    if not t_ckpt.exists():
        set_seed(seed)
        t_base = NoGraphModel(physics_dim=30, dropout=STAGE1_DROPOUT, aux_phys_dim=30)
        t_base.phys_mean.copy_(mean_30)
        t_base.phys_std.copy_(std_30)
        t_ddp = DDP(t_base, find_unused_parameters=True)
        t_ema = ModelEMA(t_base, decay=STAGE1_EMA_DECAY)
        t_opt = optim.AdamW(t_ddp.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
        t_sch = optim.lr_scheduler.CosineAnnealingLR(t_opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
        best_tv = -1.0
        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            t_ddp.train()
            g = torch.Generator().manual_seed(seed * 1000 + ep)
            perm = torch.randperm(y_tr.shape[0], generator=g)[:n_tr]
            for st in range(0, n_tr, global_bs):
                idx = perm[st + rank * local_bs : st + (rank + 1) * local_bs]
                t_opt.zero_grad(set_to_none=True)
                loss = bce(t_ddp(t_tr[idx], m_tr[idx], s_tr[idx], p30_tr[idx]), y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(t_ddp.parameters(), 2.0)
                t_opt.step()
                t_ema.update(t_base)
            t_sch.step()
            vt = torch.zeros(1, dtype=torch.float64)
            if rank == 0:
                aps, _, _ = eval_flat_model(t_ema.ema, val_flat, torch.device("cpu"), "physics_30_fixed", batch_size=1024)
                vt[0] = aps
            dist.broadcast(vt, src=0)
            if float(vt[0]) > best_tv:
                best_tv = float(vt[0])
                if rank == 0:
                    _atomic_save_state_dict(t_ema.ema.state_dict(), t_ckpt)
            if rank == 0:
                print(f"[ZeroSeed Teacher30D] Ep {ep}/{epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={float(vt[0]):.4f}", flush=True)
        dist.barrier()

    # 2. Student LUPI 6D DDP (skip if already trained)
    if not l_ckpt.exists():
        teacher_frozen = NoGraphModel(physics_dim=30, dropout=STAGE1_DROPOUT, aux_phys_dim=30)
        teacher_frozen.load_state_dict(torch.load(t_ckpt, map_location="cpu", weights_only=True))
        teacher_frozen.eval()
        set_seed(seed)
        l_base = NoGraphModel(physics_dim=6, dropout=STAGE1_DROPOUT, aux_phys_dim=30)
        l_base.phys_mean.copy_(mean_6)
        l_base.phys_std.copy_(std_6)
        l_ddp = DDP(l_base)
        l_ema = ModelEMA(l_base, decay=STAGE1_EMA_DECAY)
        l_opt = optim.AdamW(l_ddp.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
        l_sch = optim.lr_scheduler.CosineAnnealingLR(l_opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
        best_lv = -1.0
        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            l_ddp.train()
            g = torch.Generator().manual_seed(seed * 2000 + ep)
            perm = torch.randperm(y_tr.shape[0], generator=g)[:n_tr]
            for st in range(0, n_tr, global_bs):
                idx = perm[st + rank * local_bs : st + (rank + 1) * local_bs]
                l_opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    t_log, t_h, _ = teacher_frozen(t_tr[idx], m_tr[idx], s_tr[idx], p30_tr[idx], return_latent=True)
                    p30_tgt = (p30_tr[idx] - mean_30) / std_30
                s_log, s_h, s_aux = l_ddp(t_tr[idx], m_tr[idx], s_tr[idx], p6_tr[idx], return_latent=True)
                loss = lupi_fn(s_log, s_h, s_aux, t_log, t_h, p30_tgt, y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(l_ddp.parameters(), 2.0)
                l_opt.step()
                l_ema.update(l_base)
            l_sch.step()
            vt = torch.zeros(1, dtype=torch.float64)
            if rank == 0:
                aps, _, _ = eval_flat_model(l_ema.ema, val_flat, torch.device("cpu"), "physics_6", batch_size=1024)
                vt[0] = aps
            dist.broadcast(vt, src=0)
            if float(vt[0]) > best_lv:
                best_lv = float(vt[0])
                if rank == 0:
                    _atomic_save_state_dict(l_ema.ema.state_dict(), l_ckpt)
            if rank == 0:
                print(f"[ZeroSeed LUPI6D] Ep {ep}/{epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={float(vt[0]):.4f}", flush=True)
        dist.barrier()
        del teacher_frozen

    # 3. DuplexOnly DDP (skip if already trained)
    if not d_ckpt.exists():
        set_seed(seed)
        d_base = DuplexOnlyModel(dropout=STAGE1_DROPOUT)
        d_ddp = DDP(d_base)
        d_ema = ModelEMA(d_base, decay=STAGE1_EMA_DECAY)
        d_opt = optim.AdamW(d_ddp.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
        d_sch = optim.lr_scheduler.CosineAnnealingLR(d_opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
        best_dv = -1.0
        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            d_ddp.train()
            g = torch.Generator().manual_seed(seed * 3000 + ep)
            perm = torch.randperm(y_tr.shape[0], generator=g)[:n_tr]
            for st in range(0, n_tr, global_bs):
                idx = perm[st + rank * local_bs : st + (rank + 1) * local_bs]
                d_opt.zero_grad(set_to_none=True)
                loss = bce(d_ddp(t_tr[idx], m_tr[idx], s_tr[idx]), y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(d_ddp.parameters(), 2.0)
                d_opt.step()
                d_ema.update(d_base)
            d_sch.step()
            vt = torch.zeros(1, dtype=torch.float64)
            if rank == 0:
                aps, _, _ = eval_flat_model(d_ema.ema, val_flat, torch.device("cpu"), None, batch_size=1024)
                vt[0] = aps
            dist.broadcast(vt, src=0)
            if float(vt[0]) > best_dv:
                best_dv = float(vt[0])
                if rank == 0:
                    _atomic_save_state_dict(d_ema.ema.state_dict(), d_ckpt)
            if rank == 0:
                print(f"[ZeroSeed DuplexOnly] Ep {ep}/{epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={float(vt[0]):.4f}", flush=True)
        dist.barrier()
    elif rank == 0:
        # Evaluate saved checkpoints dynamically on val_disj so zero numbers are ever hardcoded
        m_t = NoGraphModel(physics_dim=30, dropout=STAGE1_DROPOUT, aux_phys_dim=30)
        m_t.load_state_dict(torch.load(t_ckpt, map_location="cpu", weights_only=True))
        best_tv, _, _ = eval_flat_model(m_t, val_flat, torch.device("cpu"), "physics_30_fixed", batch_size=1024)
        m_l = NoGraphModel(physics_dim=6, dropout=STAGE1_DROPOUT, aux_phys_dim=30)
        m_l.load_state_dict(torch.load(l_ckpt, map_location="cpu", weights_only=True))
        best_lv, _, _ = eval_flat_model(m_l, val_flat, torch.device("cpu"), "physics_6", batch_size=1024)
        m_d = DuplexOnlyModel(dropout=STAGE1_DROPOUT)
        m_d.load_state_dict(torch.load(d_ckpt, map_location="cpu", weights_only=True))
        best_dv, _, _ = eval_flat_model(m_d, val_flat, torch.device("cpu"), None, batch_size=1024)
        print(f"[ZeroSeedDDP] Reused saved Stage-1 ckpts (ValDisj APS: T30={best_tv:.4f}, LUPI6={best_lv:.4f}, Dup={best_dv:.4f})", flush=True)
    del t_tr, m_tr, s_tr, p30_tr, p6_tr, y_tr

    # 4. 8-Rank Sharded Stage-2 Window Re-encoding
    if rank == 0:
        print("[ZeroSeedDDP] Sharded re-encoding of Stage 2 Agarwal train/val & McGeary test windows...", flush=True)
    enc = Stage2WindowEncoder(device=torch.device("cpu"), nograph_ckpt=l_ckpt, duplex_ckpt=d_ckpt)
    tr_csr = _reencode_vienna_sharded("tr", ART_DIR / "stage2_agarwal_train_csr_vienna.pt", enc, bayes_shift, rank, world_size)
    va_csr = _reencode_vienna_sharded("va", ART_DIR / "stage2_agarwal_val_csr_vienna.pt", enc, bayes_shift, rank, world_size)
    te_csr = _reencode_vienna_sharded("te", ART_DIR / "stage2_mcgeary_test_csr_vienna.pt", enc, bayes_shift, rank, world_size)

    # 5. Parallel 3-Seed Stage-2 Training on Ranks 0, 1, 2 (reuse any already completed seed)
    if rank in (0, 1, 2):
        s2_seed = 42 + rank
        pred_npy = SHARD_TMP_DIR / f"s2_pred_seed{s2_seed}.npy"
        if pred_npy.exists():
            print(f"[ZeroSeed Stage2 s={s2_seed}] Reused saved predictions {pred_npy.name}", flush=True)
        else:
            ds_tr, ds_va, ds_te = CSRUTRDataset(tr_csr), CSRUTRDataset(va_csr), CSRUTRDataset(te_csr)
            tr_ld = DataLoader(ds_tr, batch_size=256, shuffle=True, collate_fn=make_csr_collate_fn(ds_tr))
            va_ld = DataLoader(ds_va, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_va))
            te_ld = DataLoader(ds_te, batch_size=512, shuffle=False, collate_fn=make_csr_collate_fn(ds_te))

            set_seed(s2_seed)
            model = GeoTarget3UTRRepressionNet()
            opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=2e-5)
            crit = nn.MSELoss()
            best_r, best_sd = -1e9, None
            for _ in range(1, 21):
                model.train()
                for xb, mb, gb, yb in tr_ld:
                    opt.zero_grad(set_to_none=True)
                    p, _ = model(xb, mb, gb)
                    loss = crit(p, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                model.eval()
                vpl, vtl = [], []
                with torch.no_grad():
                    for xb, mb, gb, yb in va_ld:
                        p, _ = model(xb, mb, gb)
                        vpl.append(p.numpy())
                        vtl.append(yb.numpy())
                vr = float(pearsonr(np.concatenate(vtl), np.concatenate(vpl))[0])
                if vr > best_r:
                    best_r = vr
                    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_sd)
            model.eval()
            tpl = []
            with torch.no_grad():
                for xb, mb, gb, _ in te_ld:
                    p, _ = model(xb, mb, gb)
                    tpl.append(p.numpy())
            np.save(pred_npy, np.concatenate(tpl).astype(np.float64))
            print(f"[ZeroSeed Stage2 s={s2_seed}] Finished 20 epochs (best Val r={best_r:.4f})", flush=True)

    dist.barrier()

    if rank == 0:
        ens_p = np.mean([np.load(SHARD_TMP_DIR / f"s2_pred_seed{s}.npy") for s in (42, 43, 44)], axis=0)
        df_s2 = pd.read_parquet(ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_predictions.parquet")
        y_test = df_s2["log2fc"].to_numpy(dtype=np.float64)
        disj_m = df_s2["is_utr_disjoint"].to_numpy(dtype=bool)

        def _m(yt: np.ndarray, yp: np.ndarray) -> dict:
            return {
                "pearson_r": float(pearsonr(yt, yp)[0]),
                "spearman_rho": float(spearmanr(yt, yp)[0]),
                "r2": float(r2_score(yt, yp)),
                "rmse": math.sqrt(float(mean_squared_error(yt, yp))),
                "auroc": float(roc_auc_score((yt < -0.05).astype(int), -yp)),
            }

        per_mir = {}
        for mir in sorted(df_s2["miRNA"].unique()):
            mm = (df_s2["miRNA"] == mir).to_numpy()
            per_mir[mir] = {
                "zero_seed_s1_r": float(pearsonr(y_test[mm], ens_p[mm])[0]),
                "baseline_s1_r": float(pearsonr(y_test[mm], df_s2["GeoTarget_3UTR"].to_numpy()[mm])[0]),
                "mirbind2_r": float(pearsonr(y_test[mm], df_s2["miRBind2_3UTR"].to_numpy()[mm])[0]),
                "zero_seed_s1_rho": float(spearmanr(y_test[mm], ens_p[mm])[0]),
                "baseline_s1_rho": float(spearmanr(y_test[mm], df_s2["GeoTarget_3UTR"].to_numpy()[mm])[0]),
                "mirbind2_rho": float(spearmanr(y_test[mm], df_s2["miRBind2_3UTR"].to_numpy()[mm])[0]),
            }

        zs_res = {
            "stage1_n_before_purge": n_before,
            "stage1_n_purged_7mir_seed6_seed7": n_purged,
            "stage1_n_after_purge": n_after,
            "pi_train_purged": pi_tr,
            "val_disjoint_aps_teacher30d": best_tv,
            "val_disjoint_aps_lupi6d": best_lv,
            "val_disjoint_aps_duplexonly": best_dv,
            "Full_McGeary2019_ZeroSeedS1": _m(y_test, ens_p),
            "Full_McGeary2019_BaselineS1": _m(y_test, df_s2["GeoTarget_3UTR"].to_numpy()),
            "Strictly_UTR_Disjoint_ZeroSeedS1": _m(y_test[disj_m], ens_p[disj_m]),
            "Strictly_UTR_Disjoint_BaselineS1": _m(y_test[disj_m], df_s2["GeoTarget_3UTR"].to_numpy()[disj_m]),
            "per_mirna": per_mir,
            "elapsed_sec": round(time.monotonic() - t0_all, 1),
        }
        tmpz = OUT_DIR / "stage2_zero_test_seed_control.json.tmp"
        tmpz.write_text(json.dumps(zs_res, indent=2), encoding="utf-8")
        tmpz.replace(OUT_DIR / "stage2_zero_test_seed_control.json")
        print(f"[ZeroSeedDDP] Saved stage2_zero_test_seed_control.json in {zs_res['elapsed_sec']}s! Full r={zs_res['Full_McGeary2019_ZeroSeedS1']['pearson_r']:.4f}, Disj r={zs_res['Strictly_UTR_Disjoint_ZeroSeedS1']['pearson_r']:.4f}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
