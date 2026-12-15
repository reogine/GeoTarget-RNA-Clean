"""2D block-disjoint Stage 1 split builder and zero-leakage verification."""
from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

from unified_cleanroom.config import (
    MANAKOV_TSV_PATH,
    PROVENANCE_DIR,
    STAGE1_DATA_DIR,
    STAGE1_SPLIT_MANIFEST,
    V26_DATASET_PATH,
)
from unified_cleanroom.data.features import normalize_rna

_MIRBASE_ID_RE = re.compile(
    r"^(?:[a-z]{3,4}-)?(?:mir|let)-[0-9]+[a-z]?(?:-\d+)?(?:-(?:5p|3p))?(?:[.*]\d*)?$",
    re.IGNORECASE,
)


def canonicalize_mirna_id(val: object) -> str:
    """Canonicalize a miRBase ID or raw nucleotide sequence."""
    if val is None:
        return ""
    raw = re.sub(r"\s+", "", str(val))
    if not raw:
        return ""
    if _MIRBASE_ID_RE.match(raw):
        low = raw.lower()
        low = re.sub(r"^[a-z]{3,4}-(?=(?:mir|let)-)", "", low)
        low = re.sub(r"(?:\.\d+|\*)+$", "", low)
        low = re.sub(r"-(?:5p|3p)$", "", low)
        low = re.sub(r"(?:\.\d+|\*)+$", "", low)
        return low
    return raw.upper().replace("T", "U")


def build_stage1_2d_disjoint_split(
    seed: int = 42,
    n_val_seeds: int = 100,
    max_seed_count: int = 15000,
    val_cluster_frac: float = 0.15,
) -> dict:
    """Construct a 2D block-disjoint (seed x gene_cluster_ID) split over v26 train+val pool."""
    df_v26 = pd.read_csv(
        V26_DATASET_PATH,
        usecols=["gene", "noncodingRNA", "noncodingRNA_name", "label", "gene_cluster_ID"],
    )
    legacy_tr = np.load(PROVENANCE_DIR / "train_indices.npy")
    legacy_va = np.load(PROVENANCE_DIR / "val_indices.npy")
    legacy_lo = np.load(PROVENANCE_DIR / "leftout_indices.npy")

    pool_idx = np.sort(np.concatenate([legacy_tr, legacy_va])).astype(np.int64)
    sub = df_v26.iloc[pool_idx].copy()
    sub["orig_idx"] = pool_idx
    sub["gene_u"] = sub["gene"].map(normalize_rna)
    sub["mir_u"] = sub["noncodingRNA"].map(normalize_rna)
    sub["seed"] = sub["mir_u"].str[1:8]
    sub["clust"] = sub["gene_cluster_ID"].astype(str).str.strip()

    seed_counts = sub["seed"].value_counts()
    non_hub_seeds = sorted(seed_counts[seed_counts <= max_seed_count].index.tolist())
    uniq_clusts = sorted(sub["clust"].unique().tolist())

    rng = np.random.default_rng(seed)
    val_seeds = set(rng.choice(non_hub_seeds, size=min(n_val_seeds, len(non_hub_seeds)), replace=False).tolist())
    n_val_clusts = max(1, int(round(val_cluster_frac * len(uniq_clusts))))
    val_clusts = set(rng.choice(uniq_clusts, size=n_val_clusts, replace=False).tolist())

    in_val_seed = sub["seed"].isin(val_seeds)
    in_val_clust = sub["clust"].isin(val_clusts)

    tr_mask = (~in_val_seed) & (~in_val_clust)
    tr_df = sub[tr_mask]
    tr_targets = set(tr_df["gene_u"].unique().tolist())
    tr_mirnas = set(tr_df["mir_u"].unique().tolist())

    va_mask = in_val_seed & in_val_clust & (~sub["gene_u"].isin(tr_targets)) & (~sub["mir_u"].isin(tr_mirnas))
    va_df = sub[va_mask]

    train_indices = np.sort(tr_df["orig_idx"].to_numpy(dtype=np.int64))
    val_indices = np.sort(va_df["orig_idx"].to_numpy(dtype=np.int64))
    leftout_indices = np.sort(legacy_lo.astype(np.int64))

    STAGE1_DATA_DIR.mkdir(parents=True, exist_ok=True)
    STAGE1_SPLIT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    tr_idx_path = STAGE1_DATA_DIR / "stage1_train_indices.npy"
    va_idx_path = STAGE1_DATA_DIR / "stage1_val_indices.npy"
    lo_idx_path = STAGE1_DATA_DIR / "stage1_leftout_indices.npy"
    np.save(tr_idx_path, train_indices)
    np.save(va_idx_path, val_indices)
    np.save(lo_idx_path, leftout_indices)

    train_mirnas_list = sorted(tr_mirnas)
    train_targets_list = sorted(tr_targets)
    train_clusters_list = sorted(tr_df["clust"].unique().tolist())
    val_clusters_list = sorted(va_df["clust"].unique().tolist())
    train_seeds_list = sorted(tr_df["seed"].unique().tolist())
    val_seeds_list = sorted(va_df["seed"].unique().tolist())

    paths = {
        "train_mirnas_path": STAGE1_DATA_DIR / "train_mirnas.json",
        "train_targets_path": STAGE1_DATA_DIR / "train_targets.json",
        "train_gene_clusters_path": STAGE1_DATA_DIR / "train_gene_clusters.json",
        "val_disjoint_gene_clusters_path": STAGE1_DATA_DIR / "val_disjoint_gene_clusters.json",
        "train_seeds_path": STAGE1_DATA_DIR / "train_seeds.json",
        "val_disjoint_seeds_path": STAGE1_DATA_DIR / "val_disjoint_seeds.json",
    }
    payloads = {
        "train_mirnas_path": train_mirnas_list,
        "train_targets_path": train_targets_list,
        "train_gene_clusters_path": train_clusters_list,
        "val_disjoint_gene_clusters_path": val_clusters_list,
        "train_seeds_path": train_seeds_list,
        "val_disjoint_seeds_path": val_seeds_list,
    }
    for key, p in paths.items():
        p.write_text(json.dumps(payloads[key]), encoding="utf-8")

    root = V26_DATASET_PATH.parent
    manifest = {
        "split_protocol": "2D_block_disjoint_seed_x_gene_cluster",
        "seed": seed,
        "n_train": int(len(train_indices)),
        "n_train_pos": int(tr_df["label"].sum()),
        "n_val_disjoint": int(len(val_indices)),
        "n_val_disjoint_pos": int(va_df["label"].sum()),
        "n_dropped_cross": int(len(sub) - len(train_indices) - len(val_indices)),
        "n_leftout_quarantined": int(len(leftout_indices)),
        "pi_train": float(tr_df["label"].mean()),
        "pi_val_disjoint": float(va_df["label"].mean()),
        "train_indices_path": tr_idx_path.relative_to(root).as_posix(),
        "val_indices_path": va_idx_path.relative_to(root).as_posix(),
        "leftout_indices_path": lo_idx_path.relative_to(root).as_posix(),
        **{k: v.relative_to(root).as_posix() for k, v in paths.items()},
    }
    STAGE1_SPLIT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    check_leakage(root=root, manifest_path=STAGE1_SPLIT_MANIFEST)
    return manifest


def check_leakage(root: Path | None = None, manifest_path: Path | None = None) -> dict:
    """Assert zero leakage across Stage 1 train, val_disjoint, leftout, and Manakov2022_leftout."""
    if root is None:
        root = V26_DATASET_PATH.parent
    if manifest_path is None:
        manifest_path = STAGE1_SPLIT_MANIFEST

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tr_idx = set(np.load(root / manifest["train_indices_path"]).tolist())
    va_idx = set(np.load(root / manifest["val_indices_path"]).tolist())
    lo_idx = set(np.load(root / manifest["leftout_indices_path"]).tolist())

    assert len(tr_idx) > 0 and len(va_idx) > 0, "Empty train or val_disjoint index set"
    assert not (tr_idx & va_idx), f"train/val index overlap: {len(tr_idx & va_idx)}"
    assert not (tr_idx & lo_idx), f"train/leftout index overlap: {len(tr_idx & lo_idx)}"
    assert not (va_idx & lo_idx), f"val/leftout index overlap: {len(va_idx & lo_idx)}"

    tr_mirnas = {canonicalize_mirna_id(m) for m in json.loads((root / manifest["train_mirnas_path"]).read_text())}
    tr_clusts = set(json.loads((root / manifest["train_gene_clusters_path"]).read_text()))
    va_clusts = set(json.loads((root / manifest["val_disjoint_gene_clusters_path"]).read_text()))
    tr_seeds = {normalize_rna(s) for s in json.loads((root / manifest["train_seeds_path"]).read_text())}
    va_seeds = {normalize_rna(s) for s in json.loads((root / manifest["val_disjoint_seeds_path"]).read_text())}

    assert len(va_clusts) > 0, "val_disjoint_gene_clusters is empty"
    assert len(va_seeds) > 0, "val_disjoint_seeds is empty"
    assert not (tr_clusts & va_clusts), f"Cluster leakage: {len(tr_clusts & va_clusts)}"
    assert not (tr_seeds & va_seeds), f"Seed leakage: {len(tr_seeds & va_seeds)}"

    df_man = pd.read_csv(MANAKOV_TSV_PATH, sep="\t", usecols=["noncodingRNA"])
    man_mirnas = {canonicalize_mirna_id(m) for m in df_man["noncodingRNA"].tolist()}
    mir_ov = tr_mirnas & man_mirnas
    assert not mir_ov, f"Manakov miRNA leakage vs train: {len(mir_ov)}"

    return {
        "train_val_index_overlap": 0,
        "cluster_overlap": 0,
        "seed_overlap": 0,
        "manakov_mirna_overlap": 0,
        "n_val_disjoint_clusters": len(va_clusts),
        "n_val_disjoint_seeds": len(va_seeds),
    }
