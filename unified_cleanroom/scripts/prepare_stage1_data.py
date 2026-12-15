"""Prepare Stage 1 2D block-disjoint split and optional flat tensor cache."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from unified_cleanroom.config import STAGE1_SPLIT_MANIFEST
from unified_cleanroom.data.dataset import build_stage1_flat_cache
from unified_cleanroom.data.splits import build_stage1_2d_disjoint_split, check_leakage


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Stage 1 2D block-disjoint split and caches.")
    parser.add_argument("--flat-cache", action="store_true", help="Build stage1_flat_cache.pt from production_v1.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = build_stage1_2d_disjoint_split(seed=args.seed)
    leak_report = check_leakage(root=PROJECT_ROOT, manifest_path=STAGE1_SPLIT_MANIFEST)
    print(f"[Split] train={manifest['n_train']:,} (pi={manifest['pi_train']:.6f}) | "
          f"val_disjoint={manifest['n_val_disjoint']:,} (pi={manifest['pi_val_disjoint']:.6f}) | "
          f"dropped={manifest['n_dropped_cross']:,}")
    print(f"[Leakage Check] {json.dumps(leak_report)}")

    if args.flat_cache:
        tr_idx = np.load(PROJECT_ROOT / manifest["train_indices_path"])
        va_idx = np.load(PROJECT_ROOT / manifest["val_indices_path"])
        out_p = build_stage1_flat_cache(tr_idx, va_idx)
        print(f"[Flat Cache] Saved {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
