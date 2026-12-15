#!/usr/bin/env python3
"""Multi-node CPU DDP trainer (global_bs=512 with SyncBatchNorm) for MB_DuplexOnly_Seed42."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.config import STAGE1_DROPOUT, STAGE1_EMA_DECAY, STAGE1_ETA_MIN, STAGE1_LR, STAGE1_WEIGHT_DECAY
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, ModelEMA
from unified_cleanroom.train.trainer_stage1 import _atomic_save_state_dict, eval_flat_model, set_seed

EXP_DIR = ROOT / "mirbench_scale_experiment"
CACHE_PATH = EXP_DIR / "cache" / "mirbench_full_flat_cache.pt"
CKPT_DIR = EXP_DIR / "outputs" / "checkpoints"


def main() -> None:
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "24"))
    torch.set_num_threads(threads)
    rank = int(os.environ["SLURM_PROCID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ.setdefault("MASTER_PORT", "29548")
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    seed = 42
    epochs = 4
    global_bs = 512
    local_bs = global_bs // world_size
    d_ckpt = CKPT_DIR / f"duplex_only_seed{seed}.pt"
    done_p = d_ckpt.with_suffix(".pt.done")
    if d_ckpt.exists() and done_p.exists():
        if rank == 0:
            print("[DDP-Duplex] Already completed.", flush=True)
        dist.destroy_process_group()
        return

    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    tr = cache["tr_flat"]
    va = cache["val_disj_flat"]
    val_flat = {
        "t_tok": va["t_tok"].to(torch.long),
        "m_tok": va["m_tok"].to(torch.long),
        "stem_mask": va["stem_mask"].to(torch.float32),
        "y": va["y"].to(torch.float32),
    }
    t_tr = tr["t_tok"].to(torch.long)
    m_tr = tr["m_tok"].to(torch.long)
    s_tr = tr["stem_mask"].to(torch.float32)
    y_tr = tr["y"].to(torch.float32)
    del cache, tr, va

    n_tr = (y_tr.shape[0] // global_bs) * global_bs
    set_seed(seed)
    base = DuplexOnlyModel(dropout=STAGE1_DROPOUT)
    ddp_m = DDP(base)
    ema = ModelEMA(base, decay=STAGE1_EMA_DECAY)
    opt = optim.AdamW(ddp_m.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
    bce = nn.BCEWithLogitsLoss()
    best_v = -1.0

    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        ddp_m.train()
        g = torch.Generator()
        g.manual_seed(seed * 1000 + ep)
        perm = torch.randperm(y_tr.shape[0], generator=g)[:n_tr]
        for step_s in range(0, n_tr, global_bs):
            r_s = step_s + rank * local_bs
            idx = perm[r_s:r_s + local_bs]
            opt.zero_grad(set_to_none=True)
            loss = bce(ddp_m(t_tr[idx], m_tr[idx], s_tr[idx]), y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_m.parameters(), 2.0)
            opt.step()
            ema.update(base)
        sched.step()
        val_t = torch.zeros(1, dtype=torch.float64)
        if rank == 0:
            ev_m = DuplexOnlyModel(dropout=STAGE1_DROPOUT)
            ev_m.load_state_dict(ema.ema.state_dict())
            aps, _, _ = eval_flat_model(ev_m, val_flat, torch.device("cpu"), None, batch_size=1024)
            val_t[0] = aps
        dist.broadcast(val_t, src=0)
        val_aps = float(val_t[0].item())
        if val_aps > best_v:
            best_v = val_aps
            if rank == 0:
                _atomic_save_state_dict(ema.ema.state_dict(), d_ckpt)
        if rank == 0:
            print(f"[DuplexOnly s={seed}] Ep {ep}/{epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_v:.4f})", flush=True)

    if rank == 0:
        done_p.write_text("ok\n", encoding="utf-8")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
