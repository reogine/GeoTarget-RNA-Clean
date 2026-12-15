"""Stage 1 flat-tensor and PyG dataset assembly indexed by the 2D block-disjoint split."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from unified_cleanroom.config import (
    KLIMENTOVA_TSV_PATH,
    MANAKOV_TSV_PATH,
    MIRBENCH_CACHE_PATH,
    PROD_FEAT_DIR,
    STAGE1_DATA_DIR,
    V26_DATASET_PATH,
    V2_CACHE_DIR,
)
from unified_cleanroom.data.features import (
    encode_sequences_and_fixed_extra_8d,
    sanitize_physics_22d,
)


def build_stage1_flat_cache(
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    out_path: Path | None = None,
) -> Path:
    """Assemble contiguous flat tensors for the 2D block-disjoint Stage 1 split and miRBench cohorts.

    Stores both legacy extra_8d (for baseline Stage 1 parity) and fixed extra_8d
    (with D5 central/supplementary [8:12]/[12:17] slicing after RNA normalization),
    while zero-filling p22[:, 20:22] and p22[:, 15:17].
    """
    if out_path is None:
        out_path = STAGE1_DATA_DIR / "stage1_flat_cache.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_v26 = pd.read_csv(V26_DATASET_PATH, usecols=["gene", "noncodingRNA", "label"])
    v26_seq_cache = torch.load(V2_CACHE_DIR / "v26_seq_and_antiparallel_cache.pt", map_location="cpu")
    t_tok_all = v26_seq_cache["t_tok"]
    m_tok_all = v26_seq_cache["m_tok"]
    legacy_e8_all = v26_seq_cache["extra_8d"]

    print("[Dataset] Recomputing D5-fixed extra_8d across v26 train+val indices...", flush=True)
    needed_idx = np.sort(np.concatenate([train_indices, val_indices]))
    n_v26 = len(df_v26)
    fixed_e8_all = torch.zeros((n_v26, 8), dtype=torch.float32)
    _, _, fixed_e8_sub = encode_sequences_and_fixed_extra_8d(
        df_v26["gene"].iloc[needed_idx].to_numpy(),
        df_v26["noncodingRNA"].iloc[needed_idx].to_numpy(),
    )
    fixed_e8_all[torch.from_numpy(needed_idx)] = fixed_e8_sub

    tr_set = set(train_indices.tolist())
    va_set = set(val_indices.tolist())

    def collect_pool_tensors():
        tr_parts = {"row_id": [], "stem": [], "p22": [], "p6": [], "y": []}
        va_parts = {"row_id": [], "stem": [], "p22": [], "p6": [], "y": []}
        for split_name in ("train", "val"):
            split_dir = PROD_FEAT_DIR / split_name
            for cf in sorted(split_dir.glob(f"{split_name}_chunk_*.pt")):
                raw = torch.load(cf, map_location="cpu")
                samples = raw if isinstance(raw, list) else raw.get("samples", raw)
                for s in samples:
                    r = int(s["row_id"])
                    if r in tr_set:
                        target_dict = tr_parts
                    elif r in va_set:
                        target_dict = va_parts
                    else:
                        continue
                    p22 = sanitize_physics_22d(s.get("physics_22d", s.get("physics_22")).view(1, 22))
                    p6 = s.get("physics_6d", s.get("physics_6")).view(1, 6).clone()
                    y_val = s["y"].view(1).float()
                    ei = s["edge_index"]
                    stem = torch.zeros((1, 50), dtype=torch.float32)
                    if ei.numel() > 0:
                        u, v = ei[0], ei[1]
                        bp = (u - v).abs() > 1
                        if bp.any():
                            stem[0, u[bp].clamp(0, 49)] = 1.0
                    target_dict["row_id"].append(r)
                    target_dict["stem"].append(stem)
                    target_dict["p22"].append(p22)
                    target_dict["p6"].append(p6)
                    target_dict["y"].append(y_val)
                print(f"  Scanned {cf.name} (tr={len(tr_parts['row_id'])}, va={len(va_parts['row_id'])})", flush=True)

        def finalize(parts: dict) -> dict:
            r_arr = torch.tensor(parts["row_id"], dtype=torch.long)
            p22 = torch.cat(parts["p22"], dim=0)
            return {
                "row_id": r_arr,
                "t_tok": t_tok_all[r_arr],
                "m_tok": m_tok_all[r_arr],
                "stem_mask": torch.cat(parts["stem"], dim=0),
                "physics_30": torch.cat([p22, legacy_e8_all[r_arr]], dim=1),
                "physics_30_fixed": torch.cat([p22, fixed_e8_all[r_arr]], dim=1),
                "physics_6": torch.cat(parts["p6"], dim=0),
                "y": torch.cat(parts["y"], dim=0),
            }

        return finalize(tr_parts), finalize(va_parts)

    tr_flat, val_flat = collect_pool_tensors()

    # External miRBench cohorts
    mirbench_cache = torch.load(MIRBENCH_CACHE_PATH, map_location="cpu")

    def build_mirbench_flat(samples: list[dict], tsv_path: Path) -> dict:
        df_tsv = pd.read_csv(tsv_path, sep="\t", usecols=["gene", "noncodingRNA"])
        _, _, fixed_e8 = encode_sequences_and_fixed_extra_8d(
            df_tsv["gene"].to_numpy(),
            df_tsv["noncodingRNA"].to_numpy(),
        )
        n_s = len(samples)
        p22 = sanitize_physics_22d(torch.cat([s["physics_22d"].view(1, 22) for s in samples], dim=0))
        e8_legacy = torch.cat([s["extra_8d"].view(1, 8) for s in samples], dim=0)
        p6 = torch.cat([s["physics_6d"].view(1, 6) for s in samples], dim=0)
        t_tok = torch.cat([s["t_tok"].view(1, 50) for s in samples], dim=0)
        m_tok = torch.cat([s["m_tok"].view(1, 26) for s in samples], dim=0)
        y_val = torch.cat([s["y"].view(-1).float() for s in samples], dim=0)
        stems = torch.zeros((n_s, 50), dtype=torch.float32)
        for idx, s in enumerate(samples):
            ei = s["edge_index"]
            if ei.numel() > 0:
                u, v = ei[0], ei[1]
                bp = (u - v).abs() > 1
                if bp.any():
                    stems[idx, u[bp].clamp(0, 49)] = 1.0
        return {
            "t_tok": t_tok,
            "m_tok": m_tok,
            "stem_mask": stems,
            "physics_30": torch.cat([p22, e8_legacy], dim=1),
            "physics_30_fixed": torch.cat([p22, fixed_e8], dim=1),
            "physics_6": p6,
            "y": y_val,
        }

    man_flat = build_mirbench_flat(mirbench_cache["AGO2_eCLIP_Manakov2022_leftout"], MANAKOV_TSV_PATH)
    klim_flat = build_mirbench_flat(mirbench_cache["AGO2_eCLIP_Klimentova2022_test"], KLIMENTOVA_TSV_PATH)

    tmp_path = out_path.with_suffix(".tmp.pt")
    torch.save(
        {
            "tr_flat": tr_flat,
            "val_disj_flat": val_flat,
            "man_flat": man_flat,
            "klim_flat": klim_flat,
        },
        tmp_path,
    )
    tmp_path.replace(out_path)
    return out_path


def load_stage1_pyg_data(train_indices: np.ndarray, val_indices: np.ndarray) -> tuple[list[Data], list[Data], list[Data], list[Data]]:
    """Load PyG Data objects for NoPhysics (Graph + Duplex) across 2D block-disjoint split & miRBench."""
    v26_seq_cache = torch.load(V2_CACHE_DIR / "v26_seq_and_antiparallel_cache.pt", map_location="cpu")
    t_tok_all = v26_seq_cache["t_tok"]
    m_tok_all = v26_seq_cache["m_tok"]

    tr_set = set(train_indices.tolist())
    va_set = set(val_indices.tolist())
    train_data: list[Data] = []
    val_data: list[Data] = []

    for split_name in ("train", "val"):
        split_dir = PROD_FEAT_DIR / split_name
        for cf in sorted(split_dir.glob(f"{split_name}_chunk_*.pt")):
            raw = torch.load(cf, map_location="cpu")
            samples = raw if isinstance(raw, list) else raw.get("samples", raw)
            for s in samples:
                r = int(s["row_id"])
                if r not in tr_set and r not in va_set:
                    continue
                ei = s["edge_index"]
                stem = torch.zeros(50, dtype=torch.float32)
                if ei.numel() > 0:
                    u, v = ei[0], ei[1]
                    bp = (u - v).abs() > 1
                    if bp.any():
                        stem[u[bp].clamp(0, 49)] = 1.0
                d = Data(
                    x=s["x"],
                    edge_index=ei,
                    edge_attr=s["edge_attr"],
                    t_tok=t_tok_all[r].unsqueeze(0),
                    m_tok=m_tok_all[r].unsqueeze(0),
                    stem_mask=stem.unsqueeze(0),
                    y=s["y"].view(-1).float(),
                    row_id=r,
                )
                if r in tr_set:
                    train_data.append(d)
                else:
                    val_data.append(d)

    mirbench_cache = torch.load(MIRBENCH_CACHE_PATH, map_location="cpu")

    def to_pyg(samples: list[dict]) -> list[Data]:
        out: list[Data] = []
        for s in samples:
            ei = s["edge_index"]
            stem = torch.zeros(50, dtype=torch.float32)
            if ei.numel() > 0:
                u, v = ei[0], ei[1]
                bp = (u - v).abs() > 1
                if bp.any():
                    stem[u[bp].clamp(0, 49)] = 1.0
            out.append(
                Data(
                    x=s["x"],
                    edge_index=ei,
                    edge_attr=s["edge_attr"],
                    t_tok=s["t_tok"].view(1, 50),
                    m_tok=s["m_tok"].view(1, 26),
                    stem_mask=stem.unsqueeze(0),
                    y=s["y"].view(-1).float(),
                    row_id=int(s["row_id"]),
                )
            )
        return out

    man_data = to_pyg(mirbench_cache["AGO2_eCLIP_Manakov2022_leftout"])
    klim_data = to_pyg(mirbench_cache["AGO2_eCLIP_Klimentova2022_test"])
    return train_data, val_data, man_data, klim_data


def load_stage1_mirbench_pyg_data() -> tuple[list[Data], list[Data]]:
    """Load PyG Data objects for external miRBench cohorts without scanning training chunks."""
    mirbench_cache = torch.load(MIRBENCH_CACHE_PATH, map_location="cpu")

    def to_pyg(samples: list[dict]) -> list[Data]:
        out: list[Data] = []
        for s in samples:
            ei = s["edge_index"]
            stem = torch.zeros(50, dtype=torch.float32)
            if ei.numel() > 0:
                u, v = ei[0], ei[1]
                bp = (u - v).abs() > 1
                if bp.any():
                    stem[u[bp].clamp(0, 49)] = 1.0
            out.append(
                Data(
                    x=s["x"],
                    edge_index=ei,
                    edge_attr=s["edge_attr"],
                    t_tok=s["t_tok"].view(1, 50),
                    m_tok=s["m_tok"].view(1, 26),
                    stem_mask=stem.unsqueeze(0),
                    y=s["y"].view(-1).float(),
                    row_id=int(s["row_id"]),
                )
            )
        return out

    man_data = to_pyg(mirbench_cache["AGO2_eCLIP_Manakov2022_leftout"])
    klim_data = to_pyg(mirbench_cache["AGO2_eCLIP_Klimentova2022_test"])
    return man_data, klim_data
