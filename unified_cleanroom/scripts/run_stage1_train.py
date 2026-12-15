"""CLI training runner for Stage 1 GeoTarget-NoGraph multi-seed & ablations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from unified_cleanroom.config import (
    STAGE1_BATCH_SIZE,
    STAGE1_CKPT_DIR,
    STAGE1_DATA_DIR,
    STAGE1_EPOCHS,
    STAGE1_SPLIT_MANIFEST,
)
from unified_cleanroom.data.dataset import build_stage1_flat_cache, load_stage1_pyg_data
from unified_cleanroom.data.splits import build_stage1_2d_disjoint_split, check_leakage
from unified_cleanroom.train.trainer_stage1 import (
    train_duplex_only_seed,
    train_no_physics_seed,
    train_nograph_seed,
    write_checkpoint_manifest,
)


def _compute_norm_stats(flat: dict, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    mean = flat[key].mean(dim=0, keepdim=True)
    std = flat[key].std(dim=0, keepdim=True).clamp(min=1e-5)
    return mean, std


def run_dry_run(device: torch.device) -> None:
    """Execute synthetic end-to-end forward/backward/EMA dry run across all model architectures."""
    print(f"[DRY-RUN] Running synthetic loader & model check on {device}...", flush=True)
    n_syn = 32
    t_tok = torch.randint(0, 4, (n_syn, 50), dtype=torch.uint8)
    m_tok = torch.randint(0, 4, (n_syn, 26), dtype=torch.uint8)
    stem_mask = torch.randint(0, 2, (n_syn, 50), dtype=torch.float32)
    p30 = torch.randn(n_syn, 30, dtype=torch.float32)
    p6 = torch.randn(n_syn, 6, dtype=torch.float32)
    y = torch.tensor([float(i % 2) for i in range(n_syn)], dtype=torch.float32)

    flat = {
        "t_tok": t_tok,
        "m_tok": m_tok,
        "stem_mask": stem_mask,
        "physics_30": p30,
        "physics_30_fixed": p30,
        "physics_6": p6,
        "y": y,
    }
    mean_30, std_30 = _compute_norm_stats(flat, "physics_30")
    mean_6, std_6 = _compute_norm_stats(flat, "physics_6")

    pyg_list = []
    ei = torch.tensor([[0, 1, 2, 10], [1, 0, 15, 2]], dtype=torch.long)
    ea = torch.ones((4, 1), dtype=torch.float32)
    for i in range(n_syn):
        pyg_list.append(
            Data(
                x=torch.randn(50, 64, dtype=torch.float32),
                edge_index=ei,
                edge_attr=ea,
                t_tok=t_tok[i:i + 1],
                m_tok=m_tok[i:i + 1],
                stem_mask=stem_mask[i:i + 1],
                y=y[i:i + 1],
                row_id=i,
            )
        )
    pyg_loader = PyGDataLoader(pyg_list, batch_size=16, shuffle=False)

    tmp_dir = STAGE1_DATA_DIR / "_dry_run_ckpts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        train_nograph_seed(42, flat, flat, mean_30, std_30, mean_6, std_6, tmp_dir, device, epochs=1, batch_size=16)
        train_duplex_only_seed(42, flat, flat, tmp_dir, device, epochs=1, batch_size=16)
        train_no_physics_seed(42, pyg_list, pyg_loader, tmp_dir, device, epochs=1, batch_size=16)
    finally:
        for f in tmp_dir.glob("*"):
            f.unlink()
        tmp_dir.rmdir()
    print("[DRY-RUN PASS] All Stage 1 models and loaders verified.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 models on 2D block-disjoint v26 split.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--build-cache", action="store_true")
    parser.add_argument("--nograph-seeds", type=str, default="", help="Comma-separated seeds for NoGraph (30D Teacher + LUPI 6D + Native 6D).")
    parser.add_argument("--duplex-only", action="store_true", help="Train DuplexOnly seed 42.")
    parser.add_argument("--fixed-teacher", action="store_true", help="Train FixedTeacher30D (+ FixedLUPI 6D student) seed 42.")
    parser.add_argument("--no-physics", action="store_true", help="Train NoPhysics (Graph + Duplex) seed 42.")
    parser.add_argument("--write-manifest", action="store_true", help="Write SHA-256 checkpoint manifest.")
    parser.add_argument("--epochs", type=int, default=STAGE1_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=STAGE1_BATCH_SIZE)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 1 Train] Device: {device}", flush=True)

    if args.dry_run:
        run_dry_run(device)
        return

    if not STAGE1_SPLIT_MANIFEST.exists():
        build_stage1_2d_disjoint_split(seed=42)
    check_leakage(root=PROJECT_ROOT, manifest_path=STAGE1_SPLIT_MANIFEST)
    manifest = json.loads(STAGE1_SPLIT_MANIFEST.read_text(encoding="utf-8"))
    tr_idx = np.load(PROJECT_ROOT / manifest["train_indices_path"])
    va_idx = np.load(PROJECT_ROOT / manifest["val_indices_path"])

    flat_cache_path = STAGE1_DATA_DIR / "stage1_flat_cache.pt"
    if args.build_cache or not flat_cache_path.exists():
        build_stage1_flat_cache(tr_idx, va_idx, out_path=flat_cache_path)

    STAGE1_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    need_flat = bool(args.nograph_seeds or args.duplex_only or args.fixed_teacher)
    if need_flat:
        fc = torch.load(flat_cache_path, map_location="cpu")
        tr_flat = fc["tr_flat"]
        val_flat = fc["val_disj_flat"]
        mean_30, std_30 = _compute_norm_stats(tr_flat, "physics_30")
        mean_30_fixed, std_30_fixed = _compute_norm_stats(tr_flat, "physics_30_fixed")
        mean_6, std_6 = _compute_norm_stats(tr_flat, "physics_6")

        if args.nograph_seeds:
            seeds = [int(s.strip()) for s in args.nograph_seeds.split(",") if s.strip()]
            for seed in seeds:
                train_nograph_seed(
                    seed=seed,
                    tr_flat=tr_flat,
                    val_flat=val_flat,
                    mean_30=mean_30,
                    std_30=std_30,
                    mean_6=mean_6,
                    std_6=std_6,
                    ckpt_dir=STAGE1_CKPT_DIR,
                    device=device,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    physics30_key="physics_30",
                    prefix="nograph",
                    train_students=True,
                )

        if args.duplex_only:
            train_duplex_only_seed(
                seed=42,
                tr_flat=tr_flat,
                val_flat=val_flat,
                ckpt_dir=STAGE1_CKPT_DIR,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
            )

        if args.fixed_teacher:
            train_nograph_seed(
                seed=42,
                tr_flat=tr_flat,
                val_flat=val_flat,
                mean_30=mean_30_fixed,
                std_30=std_30_fixed,
                mean_6=mean_6,
                std_6=std_6,
                ckpt_dir=STAGE1_CKPT_DIR,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                physics30_key="physics_30_fixed",
                prefix="fixed_d5",
                train_students=True,
            )

    if args.no_physics:
        train_data, val_data, _, _ = load_stage1_pyg_data(tr_idx, va_idx)
        val_loader = PyGDataLoader(
            val_data,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        train_no_physics_seed(
            seed=42,
            train_data=train_data,
            val_loader=val_loader,
            ckpt_dir=STAGE1_CKPT_DIR,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )

    if args.write_manifest:
        m_path = write_checkpoint_manifest(STAGE1_CKPT_DIR)
        print(f"[Manifest] Wrote {m_path}", flush=True)


if __name__ == "__main__":
    main()
