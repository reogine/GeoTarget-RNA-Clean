"""Stage 2 GeoTarget-3UTR training engine, atomic checkpointing, and SHA-256 manifest builder."""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader

from unified_cleanroom.config import STAGE2_CKPT_DIR
from unified_cleanroom.models.geotarget_stage2 import GeoTarget3UTRRepressionNet
from unified_cleanroom.train.trainer_stage1 import set_seed, sha256_file


def _atomic_save_state_dict(state_dict: dict, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".pt.tmp")
    torch.save(state_dict, tmp_path)
    tmp_path.replace(target_path)


def train_geotarget_3utr_seed(
    seed: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 20,
    lr: float = 5.0e-4,
    weight_decay: float = 1.0e-4,
    eta_min: float = 2.0e-5,
    ckpt_dir: Path = STAGE2_CKPT_DIR,
) -> tuple[np.ndarray, dict]:
    """Train one seed of GeoTarget3UTRRepressionNet and select best epoch by 2D-disjoint val_pearson_r."""
    set_seed(seed)
    model = GeoTarget3UTRRepressionNet(in_dim=266, hidden_dim=192, num_heads=4, dropout=0.20).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=eta_min)
    criterion = nn.MSELoss()

    best_val_r = -1e9
    best_epoch = -1
    history: list[dict] = []
    ckpt_path = ckpt_dir / f"geotarget_3utr_seed{seed}.pt"

    for ep in range(1, epochs + 1):
        t_ep = time.monotonic()
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for x_b, m_b, g_b, y_b in train_loader:
            x_b = x_b.to(device, non_blocking=True)
            m_b = m_b.to(device, non_blocking=True)
            g_b = g_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            preds, _ = model(x_b, m_b, g_b)
            loss = criterion(preds, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(y_b)
            tr_n += len(y_b)
        scheduler.step()

        model.eval()
        val_preds: list[np.ndarray] = []
        val_targets: list[np.ndarray] = []
        with torch.no_grad():
            for x_b, m_b, g_b, y_b in val_loader:
                p_b, _ = model(
                    x_b.to(device, non_blocking=True),
                    m_b.to(device, non_blocking=True),
                    g_b.to(device, non_blocking=True),
                )
                val_preds.append(p_b.cpu().numpy())
                val_targets.append(y_b.numpy())
        vp = np.concatenate(val_preds).astype(np.float64)
        vt = np.concatenate(val_targets).astype(np.float64)
        val_mse = float(mean_squared_error(vt, vp))
        val_r = float(pearsonr(vt, vp)[0]) if (np.std(vp) > 1e-12 and np.std(vt) > 1e-12) else 0.0
        val_rho = float(spearmanr(vt, vp)[0]) if (np.std(vp) > 1e-12 and np.std(vt) > 1e-12) else 0.0

        history.append(
            {
                "epoch": ep,
                "train_mse": tr_loss_sum / max(1, tr_n),
                "val_mse": val_mse,
                "val_pearson_r": val_r,
                "val_spearman_rho": val_rho,
                "sec": time.monotonic() - t_ep,
            }
        )
        print(
            f"  [GeoTarget-3UTR s={seed} | Ep {ep:02d}/{epochs:02d}] "
            f"train_mse={tr_loss_sum / max(1, tr_n):.5f}  val_mse={val_mse:.5f}  "
            f"val_r={val_r:.4f}  val_rho={val_rho:.4f}  ({time.monotonic() - t_ep:.1f}s)",
            flush=True,
        )

        if val_r > best_val_r:
            best_val_r = val_r
            best_epoch = ep
            state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            _atomic_save_state_dict(state_cpu, ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    te_preds: list[np.ndarray] = []
    with torch.no_grad():
        for x_b, m_b, g_b, _ in test_loader:
            p_b, _ = model(
                x_b.to(device, non_blocking=True),
                m_b.to(device, non_blocking=True),
                g_b.to(device, non_blocking=True),
            )
            te_preds.append(p_b.cpu().numpy())

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = {
        "seed": int(seed),
        "trainable_params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_val_pearson_r": float(best_val_r),
        "checkpoint_filename": ckpt_path.name,
        "history": history,
    }
    return np.concatenate(te_preds).astype(np.float64), info


def write_stage2_checkpoint_manifest(
    ckpt_dir: Path = STAGE2_CKPT_DIR,
    seed_infos: dict[str, dict] | None = None,
) -> Path:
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
        "stage": "stage2",
        "num_checkpoints": len(entries),
        "checkpoints": entries,
    }
    if seed_infos is not None:
        manifest["seed_summary"] = {
            k: {
                "seed": v["seed"],
                "trainable_params": v["trainable_params"],
                "best_epoch": v["best_epoch"],
                "best_val_pearson_r": v["best_val_pearson_r"],
                "checkpoint_filename": v["checkpoint_filename"],
            }
            for k, v in seed_infos.items()
        }
    out_path = ckpt_dir / "manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path
