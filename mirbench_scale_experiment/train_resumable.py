#!/usr/bin/env python3
"""Per-submodel resumable GPU trainer for miRBench full-scale training.
Marks each completed 4-epoch submodel (.done) and also inspects existing logs so submodels
already completed by an earlier walltime-capped SLURM job are never retrained.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified_cleanroom.config import STAGE1_DROPOUT, STAGE1_EMA_DECAY, STAGE1_ETA_MIN, STAGE1_LR, STAGE1_WEIGHT_DECAY
from unified_cleanroom.models.geotarget_stage1 import DuplexOnlyModel, ModelEMA, NoGraphModel
from unified_cleanroom.train.losses import TriLevelLUPILoss
from unified_cleanroom.train.trainer_stage1 import _atomic_save_state_dict, eval_flat_model, set_seed

EXP_DIR = ROOT / "mirbench_scale_experiment"
CACHE_PATH = EXP_DIR / "cache" / "mirbench_full_flat_cache.pt"
CKPT_DIR = EXP_DIR / "outputs" / "checkpoints"
LOG_DIR = EXP_DIR / "logs"


def _sync_done_markers_from_logs(epochs: int) -> None:
    """Mark .done for any submodel whose final epoch Ep {epochs}/{epochs} is logged."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    pat_t = re.compile(rf"\[mirbench_nograph Teacher s=(\d+)\] Ep {epochs}/{epochs}")
    pat_l = re.compile(rf"\[mirbench_nograph LUPI 6D s=(\d+)\] Ep {epochs}/{epochs}")
    pat_n = re.compile(rf"\[mirbench_nograph Native 6D s=(\d+)\] Ep {epochs}/{epochs}")
    pat_d = re.compile(rf"\[DuplexOnly s=(\d+)\] Ep {epochs}/{epochs}")
    for lf in sorted(LOG_DIR.glob("*.out")):
        txt = lf.read_text(encoding="utf-8", errors="ignore")
        for m in pat_t.finditer(txt):
            s = m.group(1)
            p = CKPT_DIR / f"mirbench_nograph_teacher_30d_seed{s}.pt"
            if p.exists() and p.stat().st_size > 1024:
                p.with_suffix(".pt.done").write_text("ok\n", encoding="utf-8")
        for m in pat_l.finditer(txt):
            s = m.group(1)
            p = CKPT_DIR / f"mirbench_nograph_student_lupi_6d_seed{s}.pt"
            if p.exists() and p.stat().st_size > 1024:
                p.with_suffix(".pt.done").write_text("ok\n", encoding="utf-8")
        for m in pat_n.finditer(txt):
            s = m.group(1)
            p = CKPT_DIR / f"mirbench_nograph_student_native_6d_seed{s}.pt"
            if p.exists() and p.stat().st_size > 1024:
                p.with_suffix(".pt.done").write_text("ok\n", encoding="utf-8")
        for m in pat_d.finditer(txt):
            s = m.group(1)
            p = CKPT_DIR / f"duplex_only_seed{s}.pt"
            if p.exists() and p.stat().st_size > 1024:
                p.with_suffix(".pt.done").write_text("ok\n", encoding="utf-8")


def _is_done(ckpt: Path) -> bool:
    return ckpt.exists() and ckpt.stat().st_size > 1024 and ckpt.with_suffix(".pt.done").exists()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--duplex-seeds", type=int, nargs="*", default=[])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()

    _sync_done_markers_from_logs(args.epochs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ResumableTrain] Device={device} | seeds={args.seeds} | duplex_seeds={args.duplex_seeds}", flush=True)

    full_cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    tr = full_cache["tr_flat"]
    va = full_cache["val_disj_flat"]
    val_flat = {
        "t_tok": va["t_tok"].to(torch.long),
        "m_tok": va["m_tok"].to(torch.long),
        "stem_mask": va["stem_mask"].to(torch.float32),
        "physics_6": va["physics_6"].to(torch.float32),
        "physics_30_fixed": va["physics_30_fixed"].to(torch.float32),
        "y": va["y"].to(torch.float32),
    }

    t_tr = tr["t_tok"].to(torch.long).to(device)
    m_tr = tr["m_tok"].to(torch.long).to(device)
    s_tr = tr["stem_mask"].to(torch.float32).to(device)
    p30_tr = tr["physics_30_fixed"].to(torch.float32).to(device)
    p6_tr = tr["physics_6"].to(torch.float32).to(device)
    y_tr = tr["y"].to(torch.float32).to(device)
    del full_cache, tr, va

    n_tr = y_tr.shape[0]
    mean_30 = p30_tr.mean(dim=0)
    std_30 = p30_tr.std(dim=0).clamp(min=1e-6)
    mean_6 = p6_tr.mean(dim=0)
    std_6 = p6_tr.std(dim=0).clamp(min=1e-6)

    bce_fn = nn.BCEWithLogitsLoss()
    lupi_fn = TriLevelLUPILoss(temperature=2.0)

    for s in args.seeds:
        t_ckpt = CKPT_DIR / f"mirbench_nograph_teacher_30d_seed{s}.pt"
        l_ckpt = CKPT_DIR / f"mirbench_nograph_student_lupi_6d_seed{s}.pt"
        n_ckpt = CKPT_DIR / f"mirbench_nograph_student_native_6d_seed{s}.pt"

        if not _is_done(t_ckpt):
            set_seed(s)
            teacher = NoGraphModel(physics_dim=30, dropout=STAGE1_DROPOUT, aux_phys_dim=30).to(device)
            teacher.phys_mean.copy_(mean_30)
            teacher.phys_std.copy_(std_30)
            t_ema = ModelEMA(teacher, decay=STAGE1_EMA_DECAY)
            t_opt = optim.AdamW(teacher.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
            t_sched = optim.lr_scheduler.CosineAnnealingLR(t_opt, T_max=args.epochs, eta_min=STAGE1_ETA_MIN)
            best_t = -1.0
            for ep in range(1, args.epochs + 1):
                t0 = time.monotonic()
                teacher.train()
                perm = torch.randperm(n_tr, device=device)
                for i in range(0, n_tr, args.batch_size):
                    idx = perm[i:i + args.batch_size]
                    t_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                        loss = bce_fn(teacher(t_tr[idx], m_tr[idx], s_tr[idx], p30_tr[idx]), y_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(teacher.parameters(), 2.0)
                    t_opt.step()
                    t_ema.update(teacher)
                t_sched.step()
                val_aps, _, _ = eval_flat_model(t_ema.ema, val_flat, device, "physics_30_fixed")
                if val_aps > best_t:
                    best_t = val_aps
                    _atomic_save_state_dict(t_ema.ema.state_dict(), t_ckpt)
                print(f"[mirbench_nograph Teacher s={s}] Ep {ep}/{args.epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_t:.4f})", flush=True)
            t_ckpt.with_suffix(".pt.done").write_text("ok\n", encoding="utf-8")
        else:
            print(f"[ResumableTrain] Teacher s={s} already done.", flush=True)

        if not _is_done(l_ckpt):
            teacher = NoGraphModel(physics_dim=30, dropout=STAGE1_DROPOUT, aux_phys_dim=30).to(device)
            teacher.load_state_dict(torch.load(t_ckpt, map_location=device, weights_only=True))
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)

            set_seed(s)
            student_lupi = NoGraphModel(physics_dim=6, dropout=STAGE1_DROPOUT, aux_phys_dim=30).to(device)
            student_lupi.phys_mean.copy_(mean_6)
            student_lupi.phys_std.copy_(std_6)
            l_ema = ModelEMA(student_lupi, decay=STAGE1_EMA_DECAY)
            l_opt = optim.AdamW(student_lupi.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
            l_sched = optim.lr_scheduler.CosineAnnealingLR(l_opt, T_max=args.epochs, eta_min=STAGE1_ETA_MIN)
            best_l = -1.0
            for ep in range(1, args.epochs + 1):
                t0 = time.monotonic()
                student_lupi.train()
                perm = torch.randperm(n_tr, device=device)
                for i in range(0, n_tr, args.batch_size):
                    idx = perm[i:i + args.batch_size]
                    l_opt.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                            t_logits, t_h, _ = teacher(t_tr[idx], m_tr[idx], s_tr[idx], p30_tr[idx], return_latent=True)
                        p30_norm = (p30_tr[idx] - mean_30) / std_30
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                        s_logits, s_h, s_aux = student_lupi(t_tr[idx], m_tr[idx], s_tr[idx], p6_tr[idx], return_latent=True)
                        loss = lupi_fn(s_logits, s_h, s_aux, t_logits, t_h, p30_norm, y_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student_lupi.parameters(), 2.0)
                    l_opt.step()
                    l_ema.update(student_lupi)
                l_sched.step()
                val_aps, _, _ = eval_flat_model(l_ema.ema, val_flat, device, "physics_6")
                if val_aps > best_l:
                    best_l = val_aps
                    _atomic_save_state_dict(l_ema.ema.state_dict(), l_ckpt)
                print(f"[mirbench_nograph LUPI 6D s={s}] Ep {ep}/{args.epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_l:.4f})", flush=True)
            l_ckpt.with_suffix(".pt.done").write_text("ok\n", encoding="utf-8")
            del teacher
        else:
            print(f"[ResumableTrain] LUPI 6D s={s} already done.", flush=True)

        if not _is_done(n_ckpt):
            set_seed(s)
            student_nat = NoGraphModel(physics_dim=6, dropout=STAGE1_DROPOUT, aux_phys_dim=30).to(device)
            student_nat.phys_mean.copy_(mean_6)
            student_nat.phys_std.copy_(std_6)
            n_ema = ModelEMA(student_nat, decay=STAGE1_EMA_DECAY)
            n_opt = optim.AdamW(student_nat.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
            n_sched = optim.lr_scheduler.CosineAnnealingLR(n_opt, T_max=args.epochs, eta_min=STAGE1_ETA_MIN)
            best_n = -1.0
            for ep in range(1, args.epochs + 1):
                t0 = time.monotonic()
                student_nat.train()
                perm = torch.randperm(n_tr, device=device)
                for i in range(0, n_tr, args.batch_size):
                    idx = perm[i:i + args.batch_size]
                    n_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                        loss = bce_fn(student_nat(t_tr[idx], m_tr[idx], s_tr[idx], p6_tr[idx]), y_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student_nat.parameters(), 2.0)
                    n_opt.step()
                    n_ema.update(student_nat)
                n_sched.step()
                val_aps, _, _ = eval_flat_model(n_ema.ema, val_flat, device, "physics_6")
                if val_aps > best_n:
                    best_n = val_aps
                    _atomic_save_state_dict(n_ema.ema.state_dict(), n_ckpt)
                print(f"[mirbench_nograph Native 6D s={s}] Ep {ep}/{args.epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_n:.4f})", flush=True)
            n_ckpt.with_suffix(".pt.done").write_text("ok\n", encoding="utf-8")
        else:
            print(f"[ResumableTrain] Native 6D s={s} already done.", flush=True)

    for ds in args.duplex_seeds:
        d_ckpt = CKPT_DIR / f"duplex_only_seed{ds}.pt"
        if not _is_done(d_ckpt):
            set_seed(ds)
            model = DuplexOnlyModel(dropout=STAGE1_DROPOUT).to(device)
            ema = ModelEMA(model, decay=STAGE1_EMA_DECAY)
            opt = optim.AdamW(model.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=STAGE1_ETA_MIN)
            best_d = -1.0
            for ep in range(1, args.epochs + 1):
                t0 = time.monotonic()
                model.train()
                perm = torch.randperm(n_tr, device=device)
                for i in range(0, n_tr, args.batch_size):
                    idx = perm[i:i + args.batch_size]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                        loss = bce_fn(model(t_tr[idx], m_tr[idx], s_tr[idx]), y_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    ema.update(model)
                sched.step()
                val_aps, _, _ = eval_flat_model(ema.ema, val_flat, device, None)
                if val_aps > best_d:
                    best_d = val_aps
                    _atomic_save_state_dict(ema.ema.state_dict(), d_ckpt)
                print(f"[DuplexOnly s={ds}] Ep {ep}/{args.epochs} ({time.monotonic()-t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_d:.4f})", flush=True)
            d_ckpt.with_suffix(".pt.done").write_text("ok\n", encoding="utf-8")
        else:
            print(f"[ResumableTrain] DuplexOnly s={ds} already done.", flush=True)


if __name__ == "__main__":
    main()
