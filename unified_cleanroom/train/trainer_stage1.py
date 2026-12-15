"""Stage 1 GPU/CPU training engine, EMA checkpointing, and SHA-256 manifest builder."""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score
from torch_geometric.loader import DataLoader as PyGDataLoader

from unified_cleanroom.config import (
    STAGE1_BATCH_SIZE,
    STAGE1_CKPT_DIR,
    STAGE1_DROPOUT,
    STAGE1_EMA_DECAY,
    STAGE1_EPOCHS,
    STAGE1_ETA_MIN,
    STAGE1_LR,
    STAGE1_WEIGHT_DECAY,
)
from unified_cleanroom.models.geotarget_stage1 import (
    DuplexOnlyModel,
    ModelEMA,
    NoGraphModel,
    NoPhysicsModel,
)
from unified_cleanroom.train.losses import TriLevelLUPILoss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def eval_flat_model(
    model: nn.Module,
    flat_data: dict,
    device: torch.device,
    physics_key: str | None = "physics_6",
    batch_size: int = 1024,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    n_rows = flat_data["y"].shape[0]
    preds: list[np.ndarray] = []
    for i in range(0, n_rows, batch_size):
        t_b = flat_data["t_tok"][i:i + batch_size].to(device, non_blocking=True)
        m_b = flat_data["m_tok"][i:i + batch_size].to(device, non_blocking=True)
        s_b = flat_data["stem_mask"][i:i + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            if physics_key is None:
                logits = model(t_b, m_b, s_b)
            else:
                p_b = flat_data[physics_key][i:i + batch_size].to(device, non_blocking=True)
                logits = model(t_b, m_b, s_b, p_b)
        preds.append(torch.sigmoid(logits.float()).cpu().numpy())
    y_prob = np.concatenate(preds).astype(np.float64)
    y_true = flat_data["y"].cpu().numpy().astype(int)
    return float(average_precision_score(y_true, y_prob)), y_prob, y_true


@torch.no_grad()
def eval_pyg_model(
    model: nn.Module,
    loader: PyGDataLoader,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            logits = model(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch,
                batch.t_tok,
                batch.m_tok,
                batch.stem_mask,
            )
        preds.append(torch.sigmoid(logits.float()).cpu().numpy())
        trues.append(batch.y.view(-1).cpu().numpy())
    y_prob = np.concatenate(preds).astype(np.float64)
    y_true = np.concatenate(trues).astype(int)
    return float(average_precision_score(y_true, y_prob)), y_prob, y_true


def _atomic_save_state_dict(state_dict: dict, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".pt.tmp")
    torch.save(state_dict, tmp_path)
    tmp_path.replace(target_path)


def train_nograph_seed(
    seed: int,
    tr_flat: dict,
    val_flat: dict,
    mean_30: torch.Tensor,
    std_30: torch.Tensor,
    mean_6: torch.Tensor,
    std_6: torch.Tensor,
    ckpt_dir: Path,
    device: torch.device,
    epochs: int = STAGE1_EPOCHS,
    batch_size: int = STAGE1_BATCH_SIZE,
    physics30_key: str = "physics_30",
    prefix: str = "nograph",
    train_students: bool = True,
) -> dict[str, Path]:
    """Train 30D Teacher, 6D LUPI Student, and 6D Native Student for GeoTarget-NoGraph."""
    n_tr = tr_flat["y"].shape[0]
    bce_fn = nn.BCEWithLogitsLoss()
    lupi_fn = TriLevelLUPILoss(temperature=2.0)

    t_tr = tr_flat["t_tok"].to(device)
    m_tr = tr_flat["m_tok"].to(device)
    s_tr = tr_flat["stem_mask"].to(device)
    p30_tr = tr_flat[physics30_key].to(device)
    p6_tr = tr_flat["physics_6"].to(device)
    y_tr = tr_flat["y"].to(device)

    mean_30_d, std_30_d = mean_30.to(device), std_30.to(device)
    mean_6_d, std_6_d = mean_6.to(device), std_6.to(device)

    # 1. Teacher 30D
    set_seed(seed)
    teacher = NoGraphModel(physics_dim=30, dropout=STAGE1_DROPOUT, aux_phys_dim=30).to(device)
    teacher.phys_mean.copy_(mean_30_d)
    teacher.phys_std.copy_(std_30_d)
    t_ckpt = ckpt_dir / f"{prefix}_teacher_30d_seed{seed}.pt"

    t_ema = ModelEMA(teacher, decay=STAGE1_EMA_DECAY)
    t_opt = optim.AdamW(teacher.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
    t_sched = optim.lr_scheduler.CosineAnnealingLR(t_opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
    best_t_val = -1.0
    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        teacher.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            t_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                logits = teacher(t_tr[idx], m_tr[idx], s_tr[idx], p30_tr[idx])
                loss = bce_fn(logits, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 2.0)
            t_opt.step()
            t_ema.update(teacher)
        t_sched.step()
        val_aps, _, _ = eval_flat_model(t_ema.ema, val_flat, device, physics30_key)
        if val_aps > best_t_val:
            best_t_val = val_aps
            _atomic_save_state_dict(t_ema.ema.state_dict(), t_ckpt)
        print(
            f"[{prefix} Teacher s={seed}] Ep {ep}/{epochs} ({time.monotonic() - t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_t_val:.4f})",
            flush=True,
        )

    saved = {"teacher_30d": t_ckpt}
    if not train_students:
        return saved

    teacher.load_state_dict(torch.load(t_ckpt, map_location=device, weights_only=True))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # 2. Student LUPI 6D
    set_seed(seed)
    student_lupi = NoGraphModel(physics_dim=6, dropout=STAGE1_DROPOUT, aux_phys_dim=30).to(device)
    student_lupi.phys_mean.copy_(mean_6_d)
    student_lupi.phys_std.copy_(std_6_d)
    l_ckpt = ckpt_dir / f"{prefix}_student_lupi_6d_seed{seed}.pt"

    l_ema = ModelEMA(student_lupi, decay=STAGE1_EMA_DECAY)
    l_opt = optim.AdamW(student_lupi.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
    l_sched = optim.lr_scheduler.CosineAnnealingLR(l_opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
    best_l_val = -1.0
    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        student_lupi.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            l_opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    t_logits, t_h, _ = teacher(t_tr[idx], m_tr[idx], s_tr[idx], p30_tr[idx], return_latent=True)
                p30_norm_target = (p30_tr[idx] - mean_30_d) / std_30_d
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                s_logits, s_h, s_aux_p30 = student_lupi(t_tr[idx], m_tr[idx], s_tr[idx], p6_tr[idx], return_latent=True)
                loss = lupi_fn(s_logits, s_h, s_aux_p30, t_logits, t_h, p30_norm_target, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student_lupi.parameters(), 2.0)
            l_opt.step()
            l_ema.update(student_lupi)
        l_sched.step()
        val_aps, _, _ = eval_flat_model(l_ema.ema, val_flat, device, "physics_6")
        if val_aps > best_l_val:
            best_l_val = val_aps
            _atomic_save_state_dict(l_ema.ema.state_dict(), l_ckpt)
        print(
            f"[{prefix} LUPI 6D s={seed}] Ep {ep}/{epochs} ({time.monotonic() - t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_l_val:.4f})",
            flush=True,
        )
    saved["student_lupi_6d"] = l_ckpt

    # 3. Student Native 6D
    set_seed(seed)
    student_nat = NoGraphModel(physics_dim=6, dropout=STAGE1_DROPOUT, aux_phys_dim=30).to(device)
    student_nat.phys_mean.copy_(mean_6_d)
    student_nat.phys_std.copy_(std_6_d)
    n_ckpt = ckpt_dir / f"{prefix}_student_native_6d_seed{seed}.pt"

    n_ema = ModelEMA(student_nat, decay=STAGE1_EMA_DECAY)
    n_opt = optim.AdamW(student_nat.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
    n_sched = optim.lr_scheduler.CosineAnnealingLR(n_opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
    best_n_val = -1.0
    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        student_nat.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            n_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                logits = student_nat(t_tr[idx], m_tr[idx], s_tr[idx], p6_tr[idx])
                loss = bce_fn(logits, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student_nat.parameters(), 2.0)
            n_opt.step()
            n_ema.update(student_nat)
        n_sched.step()
        val_aps, _, _ = eval_flat_model(n_ema.ema, val_flat, device, "physics_6")
        if val_aps > best_n_val:
            best_n_val = val_aps
            _atomic_save_state_dict(n_ema.ema.state_dict(), n_ckpt)
        print(
            f"[{prefix} Native 6D s={seed}] Ep {ep}/{epochs} ({time.monotonic() - t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_n_val:.4f})",
            flush=True,
        )
    saved["student_native_6d"] = n_ckpt
    return saved


def train_duplex_only_seed(
    seed: int,
    tr_flat: dict,
    val_flat: dict,
    ckpt_dir: Path,
    device: torch.device,
    epochs: int = STAGE1_EPOCHS,
    batch_size: int = STAGE1_BATCH_SIZE,
) -> Path:
    """Train standalone DuplexOnly ablation."""
    n_tr = tr_flat["y"].shape[0]
    bce_fn = nn.BCEWithLogitsLoss()
    t_tr = tr_flat["t_tok"].to(device)
    m_tr = tr_flat["m_tok"].to(device)
    s_tr = tr_flat["stem_mask"].to(device)
    y_tr = tr_flat["y"].to(device)

    set_seed(seed)
    model = DuplexOnlyModel(dropout=STAGE1_DROPOUT).to(device)
    ckpt = ckpt_dir / f"duplex_only_seed{seed}.pt"

    ema = ModelEMA(model, decay=STAGE1_EMA_DECAY)
    opt = optim.AdamW(model.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
    best_val = -1.0
    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                logits = model(t_tr[idx], m_tr[idx], s_tr[idx])
                loss = bce_fn(logits, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
        sched.step()
        val_aps, _, _ = eval_flat_model(ema.ema, val_flat, device, None)
        if val_aps > best_val:
            best_val = val_aps
            _atomic_save_state_dict(ema.ema.state_dict(), ckpt)
        print(
            f"[DuplexOnly s={seed}] Ep {ep}/{epochs} ({time.monotonic() - t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_val:.4f})",
            flush=True,
        )
    return ckpt


def train_no_physics_seed(
    seed: int,
    train_data: list,
    val_loader: PyGDataLoader,
    ckpt_dir: Path,
    device: torch.device,
    epochs: int = STAGE1_EPOCHS,
    batch_size: int = STAGE1_BATCH_SIZE,
) -> Path:
    """Train NoPhysics (Graph + Duplex) ablation."""
    set_seed(seed)
    model = NoPhysicsModel(dropout=STAGE1_DROPOUT).to(device)
    ckpt = ckpt_dir / f"no_physics_seed{seed}.pt"

    train_loader = PyGDataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    ema = ModelEMA(model, decay=STAGE1_EMA_DECAY)
    opt = optim.AdamW(model.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=STAGE1_ETA_MIN)
    bce_fn = nn.BCEWithLogitsLoss()
    best_val = -1.0

    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        model.train()
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                logits = model(
                    batch.x,
                    batch.edge_index,
                    batch.edge_attr,
                    batch.batch,
                    batch.t_tok,
                    batch.m_tok,
                    batch.stem_mask,
                )
                loss = bce_fn(logits, batch.y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
        sched.step()
        val_aps, _, _ = eval_pyg_model(ema.ema, val_loader, device)
        if val_aps > best_val:
            best_val = val_aps
            _atomic_save_state_dict(ema.ema.state_dict(), ckpt)
        print(
            f"[NoPhysics s={seed}] Ep {ep}/{epochs} ({time.monotonic() - t0:.1f}s) | ValDisj APS={val_aps:.4f} (best={best_val:.4f})",
            flush=True,
        )
    return ckpt


def write_checkpoint_manifest(ckpt_dir: Path = STAGE1_CKPT_DIR) -> Path:
    """Write SHA-256 manifest covering every .pt checkpoint file under ckpt_dir."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(ckpt_dir.glob("*.pt"))
    entries = []
    for p in ckpts:
        entries.append(
            {
                "filename": p.name,
                "path": p.name,
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            }
        )
    manifest = {
        "stage": "stage1",
        "num_checkpoints": len(entries),
        "checkpoints": entries,
    }
    out_path = ckpt_dir / "manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path
