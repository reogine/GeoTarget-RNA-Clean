#!/usr/bin/env python3
"""Socket-pinned multi-node CPU DDP trainer (32 ranks x 16 = 512 global batch with SyncBatchNorm)
for Seed 42 on 16 idle compute nodes (896 cores), mathematically matching single-GPU bs=512,
followed by full Manakov2022_leftout & Klimentova2022_test evaluation on Rank 0.
"""
from __future__ import annotations

import os
import subprocess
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
from unified_cleanroom.models.geotarget_stage1 import ModelEMA, NoGraphModel
from unified_cleanroom.train.losses import TriLevelLUPILoss
from unified_cleanroom.train.trainer_stage1 import _atomic_save_state_dict, eval_flat_model, set_seed

EXP_DIR = ROOT / "mirbench_scale_experiment"
CACHE_PATH = EXP_DIR / "cache" / "mirbench_full_flat_cache.pt"
CKPT_DIR = EXP_DIR / "outputs" / "checkpoints"


def _init_slurm_dist() -> tuple[int, int]:
    rank = int(os.environ["SLURM_PROCID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    if "MASTER_ADDR" not in os.environ:
        nodelist = os.environ["SLURM_NODELIST"]
        first_host = subprocess.check_output(["scontrol", "show", "hostnames", nodelist], text=True).splitlines()[0].strip()
        os.environ["MASTER_ADDR"] = first_host
    os.environ.setdefault("MASTER_PORT", "29542")
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    return rank, world_size


def main() -> None:
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "28"))
    torch.set_num_threads(threads)
    rank, world_size = _init_slurm_dist()
    device = torch.device("cpu")

    seed = 42
    epochs = 4
    global_bs = 512
    assert global_bs % world_size == 0, f"global_bs={global_bs} not divisible by world_size={world_size}"
    local_bs = global_bs // world_size

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    req_s42 = [
        CKPT_DIR / f"mirbench_nograph_teacher_30d_seed{seed}.pt",
        CKPT_DIR / f"mirbench_nograph_student_lupi_6d_seed{seed}.pt",
        CKPT_DIR / f"mirbench_nograph_student_native_6d_seed{seed}.pt",
    ]
    if all(p.exists() and p.stat().st_size > 1024 for p in req_s42):
        if rank == 0:
            print("[DDP] Seed 42 checkpoints already complete!", flush=True)
        dist.destroy_process_group()
        return

    if rank == 0:
        print(f"[DDP] World={world_size} ranks x {threads} threads ({world_size * threads} cores), local_bs={local_bs}, global_bs={global_bs}", flush=True)

    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    tr = cache["tr_flat"]
    val_flat = {
        "t_tok": cache["val_disj_flat"]["t_tok"].to(torch.long),
        "m_tok": cache["val_disj_flat"]["m_tok"].to(torch.long),
        "stem_mask": cache["val_disj_flat"]["stem_mask"].to(torch.float32),
        "physics_6": cache["val_disj_flat"]["physics_6"].to(torch.float32),
        "physics_30_fixed": cache["val_disj_flat"]["physics_30_fixed"].to(torch.float32),
        "y": cache["val_disj_flat"]["y"].to(torch.float32),
    }

    t_tr = tr["t_tok"].to(torch.long)
    m_tr = tr["m_tok"].to(torch.long)
    s_tr = tr["stem_mask"].to(torch.float32)
    p30_tr = tr["physics_30_fixed"].to(torch.float32)
    p6_tr = tr["physics_6"].to(torch.float32)
    y_tr = tr["y"].to(torch.float32)
    del cache, tr

    n_tr = (y_tr.shape[0] // global_bs) * global_bs
    mean_30 = p30_tr.mean(dim=0)
    std_30 = p30_tr.std(dim=0).clamp(min=1e-6)
    mean_6 = p6_tr.mean(dim=0)
    std_6 = p6_tr.std(dim=0).clamp(min=1e-6)

    bce_fn = nn.BCEWithLogitsLoss()
    lupi_fn = TriLevelLUPILoss(temperature=2.0)

    def _eval_rank0_ema(ema_model: nn.Module, phys_key: str) -> float:
        val_score = torch.zeros(1, dtype=torch.float64)
        if rank == 0:
            # Copy state into non-SyncBN NoGraphModel for fast single-process eval
            ev_m = NoGraphModel(physics_dim=30 if phys_key == "physics_30_fixed" else 6, dropout=STAGE1_DROPOUT, aux_phys_dim=30)
            ev_m.load_state_dict(ema_model.state_dict())
            aps, _, _ = eval_flat_model(ev_m, val_flat, device, phys_key, batch_size=1024)
            val_score[0] = aps
        dist.broadcast(val_score, src=0)
        return float(val_score[0].item())

    # 1. Teacher 30D
    t_ckpt = req_s42[0]
    if not (t_ckpt.exists() and t_ckpt.stat().st_size > 1024):
        set_seed(seed)
        t_base = NoGraphModel(physics_dim=30, dropout=STAGE1_DROPOUT, aux_phys_dim=30)
        t_base.phys_mean.copy_(mean_30)
        t_base.phys_std.copy_(std_30)
        t_sync = nn.SyncBatchNorm.convert_sync_batchnorm(t_base)
        t_ddp = DDP(t_sync, broadcast_buffers=False)
        t_ema = ModelEMA(t_sync, decay=STAGE1_EMA_DECAY)
        t_opt = optim.AdamW(t_ddp.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
        t_sched = optim.lr_scheduler.CosineAnnealingLR(t_opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
        best_t = -1.0

        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            t_ddp.train()
            g = torch.Generator()
            g.manual_seed(seed * 100 + ep)
            perm = torch.randperm(y_tr.shape[0], generator=g)[:n_tr]
            n_steps = n_tr // global_bs
            for step in range(n_steps):
                g_slice = perm[step * global_bs : (step + 1) * global_bs]
                idx = g_slice[rank * local_bs : (rank + 1) * local_bs]
                t_opt.zero_grad(set_to_none=True)
                logits = t_ddp(t_tr[idx], m_tr[idx], s_tr[idx], p30_tr[idx])
                loss = bce_fn(logits, y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(t_ddp.parameters(), 2.0)
                t_opt.step()
                t_ema.update(t_sync)
                if rank == 0 and (step + 1) % 200 == 0:
                    print(f"  [Teacher Ep {ep} | step {step+1}/{n_steps}] ({time.monotonic()-t0:.1f}s)", flush=True)
            t_sched.step()
            val_aps = _eval_rank0_ema(t_ema.ema, "physics_30_fixed")
            if val_aps > best_t:
                best_t = val_aps
                if rank == 0:
                    _atomic_save_state_dict(t_ema.ema.state_dict(), t_ckpt)
            if rank == 0:
                print(f"[DDP Teacher s={seed}] Ep {ep}/{epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_t:.4f})", flush=True)
            dist.barrier()

    teacher_frozen = NoGraphModel(physics_dim=30, dropout=STAGE1_DROPOUT, aux_phys_dim=30)
    teacher_frozen.load_state_dict(torch.load(t_ckpt, map_location="cpu", weights_only=True))
    teacher_frozen.eval()
    for p in teacher_frozen.parameters():
        p.requires_grad_(False)

    # 2. Student LUPI 6D
    l_ckpt = req_s42[1]
    if not (l_ckpt.exists() and l_ckpt.stat().st_size > 1024):
        set_seed(seed)
        l_base = NoGraphModel(physics_dim=6, dropout=STAGE1_DROPOUT, aux_phys_dim=30)
        l_base.phys_mean.copy_(mean_6)
        l_base.phys_std.copy_(std_6)
        l_sync = nn.SyncBatchNorm.convert_sync_batchnorm(l_base)
        l_ddp = DDP(l_sync, broadcast_buffers=False)
        l_ema = ModelEMA(l_sync, decay=STAGE1_EMA_DECAY)
        l_opt = optim.AdamW(l_ddp.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
        l_sched = optim.lr_scheduler.CosineAnnealingLR(l_opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
        best_l = -1.0

        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            l_ddp.train()
            g = torch.Generator()
            g.manual_seed(seed * 200 + ep)
            perm = torch.randperm(y_tr.shape[0], generator=g)[:n_tr]
            n_steps = n_tr // global_bs
            for step in range(n_steps):
                g_slice = perm[step * global_bs : (step + 1) * global_bs]
                idx = g_slice[rank * local_bs : (rank + 1) * local_bs]
                l_opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    t_logits, t_h, _ = teacher_frozen(t_tr[idx], m_tr[idx], s_tr[idx], p30_tr[idx], return_latent=True)
                    p30_norm_target = (p30_tr[idx] - mean_30) / std_30
                s_logits, s_h, s_aux_p30 = l_ddp(t_tr[idx], m_tr[idx], s_tr[idx], p6_tr[idx], return_latent=True)
                loss = lupi_fn(s_logits, s_h, s_aux_p30, t_logits, t_h, p30_norm_target, y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(l_ddp.parameters(), 2.0)
                l_opt.step()
                l_ema.update(l_sync)
                if rank == 0 and (step + 1) % 200 == 0:
                    print(f"  [LUPI Ep {ep} | step {step+1}/{n_steps}] ({time.monotonic()-t0:.1f}s)", flush=True)
            l_sched.step()
            val_aps = _eval_rank0_ema(l_ema.ema, "physics_6")
            if val_aps > best_l:
                best_l = val_aps
                if rank == 0:
                    _atomic_save_state_dict(l_ema.ema.state_dict(), l_ckpt)
            if rank == 0:
                print(f"[DDP LUPI 6D s={seed}] Ep {ep}/{epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_l:.4f})", flush=True)
            dist.barrier()

    # 3. Student Native 6D
    n_ckpt = req_s42[2]
    if not (n_ckpt.exists() and n_ckpt.stat().st_size > 1024):
        set_seed(seed)
        n_base = NoGraphModel(physics_dim=6, dropout=STAGE1_DROPOUT, aux_phys_dim=30)
        n_base.phys_mean.copy_(mean_6)
        n_base.phys_std.copy_(std_6)
        n_sync = nn.SyncBatchNorm.convert_sync_batchnorm(n_base)
        n_ddp = DDP(n_sync, broadcast_buffers=False)
        n_ema = ModelEMA(n_sync, decay=STAGE1_EMA_DECAY)
        n_opt = optim.AdamW(n_ddp.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
        n_sched = optim.lr_scheduler.CosineAnnealingLR(n_opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
        best_n = -1.0

        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            n_ddp.train()
            g = torch.Generator()
            g.manual_seed(seed * 300 + ep)
            perm = torch.randperm(y_tr.shape[0], generator=g)[:n_tr]
            n_steps = n_tr // global_bs
            for step in range(n_steps):
                g_slice = perm[step * global_bs : (step + 1) * global_bs]
                idx = g_slice[rank * local_bs : (rank + 1) * local_bs]
                n_opt.zero_grad(set_to_none=True)
                logits = n_ddp(t_tr[idx], m_tr[idx], s_tr[idx], p6_tr[idx])
                loss = bce_fn(logits, y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(n_ddp.parameters(), 2.0)
                n_opt.step()
                n_ema.update(n_sync)
                if rank == 0 and (step + 1) % 200 == 0:
                    print(f"  [Native Ep {ep} | step {step+1}/{n_steps}] ({time.monotonic()-t0:.1f}s)", flush=True)
            n_sched.step()
            val_aps = _eval_rank0_ema(n_ema.ema, "physics_6")
            if val_aps > best_n:
                best_n = val_aps
                if rank == 0:
                    _atomic_save_state_dict(n_ema.ema.state_dict(), n_ckpt)
            if rank == 0:
                print(f"[DDP Native 6D s={seed}] Ep {ep}/{epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_n:.4f})", flush=True)
            dist.barrier()

    # 4. DuplexOnly Seed 42
    d_ckpt = CKPT_DIR / f"duplex_only_seed{seed}.pt"
    if not (d_ckpt.exists() and d_ckpt.stat().st_size > 1024):
        set_seed(seed)
        from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel
        d_base = DuplexOnlyModel(dropout=STAGE1_DROPOUT)
        d_sync = nn.SyncBatchNorm.convert_sync_batchnorm(d_base)
        d_ddp = DDP(d_sync, broadcast_buffers=False)
        d_ema = ModelEMA(d_sync, decay=STAGE1_EMA_DECAY)
        d_opt = optim.AdamW(d_ddp.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
        d_sched = optim.lr_scheduler.CosineAnnealingLR(d_opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
        best_d = -1.0

        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            d_ddp.train()
            g = torch.Generator()
            g.manual_seed(seed * 400 + ep)
            perm = torch.randperm(y_tr.shape[0], generator=g)[:n_tr]
            n_steps = n_tr // global_bs
            for step in range(n_steps):
                g_slice = perm[step * global_bs : (step + 1) * global_bs]
                idx = g_slice[rank * local_bs : (rank + 1) * local_bs]
                d_opt.zero_grad(set_to_none=True)
                logits = d_ddp(t_tr[idx], m_tr[idx], s_tr[idx])
                loss = bce_fn(logits, y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(d_ddp.parameters(), 2.0)
                d_opt.step()
                d_ema.update(d_sync)
            d_sched.step()
            val_score = torch.zeros(1, dtype=torch.float64)
            if rank == 0:
                ev_d = DuplexOnlyModel(dropout=STAGE1_DROPOUT)
                ev_d.load_state_dict(d_ema.ema.state_dict())
                aps, _, _ = eval_flat_model(ev_d, val_flat, device, None, batch_size=1024)
                val_score[0] = aps
            dist.broadcast(val_score, src=0)
            val_aps = float(val_score[0].item())
            if val_aps > best_d:
                best_d = val_aps
                if rank == 0:
                    _atomic_save_state_dict(d_ema.ema.state_dict(), d_ckpt)
            if rank == 0:
                print(f"[DDP DuplexOnly s={seed}] Ep {ep}/{epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_d:.4f})", flush=True)
            dist.barrier()

    dist.destroy_process_group()

    # Rank 0 immediately runs full Seed-42 evaluation & bootstrap on Manakov + Klimentova!
    if rank == 0:
        print("[DDP Rank 0] Running full Seed-42 evaluation on Manakov2022 & Klimentova2022...", flush=True)
        subprocess.run(
            [sys.executable, str(EXP_DIR / "train_and_eval.py"), "--seeds", "42", "--eval-only"],
            check=True,
        )


if __name__ == "__main__":
    main()
