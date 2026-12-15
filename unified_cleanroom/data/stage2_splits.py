"""2D block-disjoint Stage 2 split builder (Agarwal2015 -> McGeary2019) and zero-leakage auditor."""
from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

from unified_cleanroom.config import PROJECT_ROOT, STAGE1_DATA_DIR, STAGE2_DIR
from unified_cleanroom.data.features import normalize_rna
from unified_cleanroom.data.splits import canonicalize_mirna_id

AGARWAL_TRAIN_PKL = (
    PROJECT_ROOT
    / "GeneExpression_Repression_Experiment"
    / "data"
    / "Agarwal2015_train_data"
    / "Agarwal2015_training_dataset_log2fold.pkl"
)
MCGEARY_TEST_TSV = (
    PROJECT_ROOT
    / "GeneExpression_Repression_Experiment"
    / "data"
    / "reconstructed_test_set_long.tsv"
)
STAGE2_DATA_DIR = STAGE1_DATA_DIR
STAGE2_SPLIT_MANIFEST = STAGE2_DIR / "stage2_split_manifest.json"

_NUC_SEQ_RE = re.compile(r"^[ACGTUN]+$")


def normalize_refseq(ref: object) -> str:
    """Normalize RefSeq accession by uppercasing, stripping whitespace, and dropping .version."""
    if ref is None:
        return ""
    s = re.sub(r"\s+", "", str(ref)).upper()
    return re.sub(r"\.\d+$", "", s)


def extract_7mer_m8_seed(val: object) -> str | None:
    """Extract 7mer-m8 seed [1:8] (RNA alphabet) from raw nucleotide sequences."""
    if val is None:
        return None
    raw = re.sub(r"\s+", "", str(val)).upper()
    if len(raw) >= 8 and _NUC_SEQ_RE.match(raw):
        return raw.replace("T", "U")[1:8]
    return None


def build_stage2_2d_disjoint_split(
    val_utr_frac: float = 0.20,
    n_val_mir: int = 15,
    seed: int = 42,
    save_artifacts: bool = True,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Construct strict 2D block-disjoint (utr3 x miRNA) split over Agarwal2015 and audit McGeary2019."""
    df_ag = pd.read_pickle(AGARWAL_TRAIN_PKL).reset_index(drop=True)
    df_mc = pd.read_csv(MCGEARY_TEST_TSV, sep="\t").reset_index(drop=True)

    ag_utr = df_ag["utr3"].map(normalize_rna)
    ag_ref = df_ag["RefSeq ID"].map(normalize_refseq)
    ag_mir = df_ag["miRNA"].map(normalize_rna)
    ag_seed = ag_mir.str[1:8]

    uniq_utrs = sorted(ag_utr.unique().tolist())
    uniq_mirs = sorted(ag_mir.unique().tolist())

    rng = np.random.default_rng(seed)
    n_val_utrs = max(1, int(round(val_utr_frac * len(uniq_utrs))))
    val_utrs = set(rng.choice(uniq_utrs, size=n_val_utrs, replace=False).tolist())
    val_mirs = set(rng.choice(uniq_mirs, size=min(n_val_mir, len(uniq_mirs)), replace=False).tolist())

    in_val_utr = ag_utr.isin(val_utrs)
    in_val_mir = ag_mir.isin(val_mirs)

    tr_mask = (~in_val_utr) & (~in_val_mir)
    va_mask = in_val_utr & in_val_mir

    train_indices = np.flatnonzero(tr_mask.to_numpy(dtype=bool)).astype(np.int64)
    val_indices = np.flatnonzero(va_mask.to_numpy(dtype=bool)).astype(np.int64)

    # Verify 0 overlap across all 4 axes internally
    tr_mir_set = {canonicalize_mirna_id(x) for x in ag_mir.iloc[train_indices]}
    va_mir_set = {canonicalize_mirna_id(x) for x in ag_mir.iloc[val_indices]}
    tr_seed_set = set(ag_seed.iloc[train_indices].tolist())
    va_seed_set = set(ag_seed.iloc[val_indices].tolist())
    tr_ref_set = set(ag_ref.iloc[train_indices].tolist())
    va_ref_set = set(ag_ref.iloc[val_indices].tolist())
    tr_utr_set = set(ag_utr.iloc[train_indices].tolist())
    va_utr_set = set(ag_utr.iloc[val_indices].tolist())

    assert not (tr_mir_set & va_mir_set), f"Internal Agarwal miRNA overlap: {len(tr_mir_set & va_mir_set)}"
    assert not (tr_seed_set & va_seed_set), f"Internal Agarwal seed overlap: {len(tr_seed_set & va_seed_set)}"
    assert not (tr_ref_set & va_ref_set), f"Internal Agarwal RefSeq overlap: {len(tr_ref_set & va_ref_set)}"
    assert not (tr_utr_set & va_utr_set), f"Internal Agarwal UTR overlap: {len(tr_utr_set & va_utr_set)}"

    # Verify 0 miRNA & 7mer-m8 seed overlap vs McGeary2019
    mc_mir_id_set = {canonicalize_mirna_id(x) for x in df_mc["miRNA"]}
    mc_mir_seq_set = {canonicalize_mirna_id(x) for x in df_mc["miRNA_sequence"]}
    mc_seed_set = {s for s in (extract_7mer_m8_seed(x) for x in df_mc["miRNA_sequence"]) if s}

    assert not ((tr_mir_set | va_mir_set) & mc_mir_id_set), "Agarwal vs McGeary miRBase ID overlap"
    assert not ((tr_mir_set | va_mir_set) & mc_mir_seq_set), "Agarwal vs McGeary miRNA sequence overlap"
    assert not ((tr_seed_set | va_seed_set) & mc_seed_set), "Agarwal vs McGeary 7mer-m8 seed overlap"

    # Compute McGeary2019 strictly RefSeq + 3' UTR sequence disjoint mask vs ALL Agarwal2015 rows
    all_ag_refs = tr_ref_set | va_ref_set | set(ag_ref.tolist())
    all_ag_utrs = tr_utr_set | va_utr_set | set(ag_utr.tolist())
    mc_ref = df_mc["RefSeq_ID"].map(normalize_refseq)
    mc_utr = df_mc["UTR_sequence"].map(normalize_rna)
    ref_ov_mask = mc_ref.isin(all_ag_refs)
    utr_ov_mask = mc_utr.isin(all_ag_utrs)
    mc_disjoint_mask = (~ref_ov_mask) & (~utr_ov_mask)
    mc_disjoint_indices = np.flatnonzero(mc_disjoint_mask.to_numpy(dtype=bool)).astype(np.int64)

    n_dropped_cross = int(len(df_ag) - len(train_indices) - len(val_indices))
    manifest = {
        "split_protocol": "2D_block_disjoint_utr3_x_mirna",
        "seed": int(seed),
        "val_utr_frac": float(val_utr_frac),
        "n_val_mir": int(n_val_mir),
        "n_agarwal_total": int(len(df_ag)),
        "n_train": int(len(train_indices)),
        "n_val": int(len(val_indices)),
        "n_dropped_cross": n_dropped_cross,
        "n_train_utrs": int(len(tr_utr_set)),
        "n_val_utrs": int(len(va_utr_set)),
        "n_train_mirnas": int(len(tr_mir_set)),
        "n_val_mirnas": int(len(va_mir_set)),
        "n_mcgeary_total": int(len(df_mc)),
        "n_mcgeary_utr_disjoint": int(len(mc_disjoint_indices)),
        "n_mcgeary_refseq_overlap_rows": int(ref_ov_mask.sum()),
        "n_mcgeary_utr_overlap_rows": int(utr_ov_mask.sum()),
        "n_mcgeary_union_overlap_rows": int((ref_ov_mask | utr_ov_mask).sum()),
    }

    if save_artifacts:
        STAGE2_DATA_DIR.mkdir(parents=True, exist_ok=True)
        STAGE2_SPLIT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)

        tr_idx_path = STAGE2_DATA_DIR / "stage2_train_indices.npy"
        va_idx_path = STAGE2_DATA_DIR / "stage2_val_indices.npy"
        mc_disj_path = STAGE2_DATA_DIR / "stage2_mcgeary_utr_disjoint_indices.npy"
        np.save(tr_idx_path, train_indices)
        np.save(va_idx_path, val_indices)
        np.save(mc_disj_path, mc_disjoint_indices)

        list_paths = {
            "agarwal_train_mirnas_path": STAGE2_DATA_DIR / "stage2_agarwal_train_mirnas.json",
            "agarwal_val_mirnas_path": STAGE2_DATA_DIR / "stage2_agarwal_val_mirnas.json",
            "agarwal_train_refseqs_path": STAGE2_DATA_DIR / "stage2_agarwal_train_refseqs.json",
            "agarwal_val_refseqs_path": STAGE2_DATA_DIR / "stage2_agarwal_val_refseqs.json",
            "agarwal_train_utrs_path": STAGE2_DATA_DIR / "stage2_agarwal_train_utrs.json",
            "agarwal_val_utrs_path": STAGE2_DATA_DIR / "stage2_agarwal_val_utrs.json",
            "agarwal_train_seeds_path": STAGE2_DATA_DIR / "stage2_agarwal_train_seeds.json",
            "agarwal_val_seeds_path": STAGE2_DATA_DIR / "stage2_agarwal_val_seeds.json",
        }
        payloads = {
            "agarwal_train_mirnas_path": sorted(tr_mir_set),
            "agarwal_val_mirnas_path": sorted(va_mir_set),
            "agarwal_train_refseqs_path": sorted(tr_ref_set),
            "agarwal_val_refseqs_path": sorted(va_ref_set),
            "agarwal_train_utrs_path": sorted(tr_utr_set),
            "agarwal_val_utrs_path": sorted(va_utr_set),
            "agarwal_train_seeds_path": sorted(tr_seed_set),
            "agarwal_val_seeds_path": sorted(va_seed_set),
        }
        for key, path_obj in list_paths.items():
            path_obj.write_text(json.dumps(payloads[key]), encoding="utf-8")

        manifest.update(
            {
                "train_indices_path": tr_idx_path.relative_to(PROJECT_ROOT).as_posix(),
                "val_indices_path": va_idx_path.relative_to(PROJECT_ROOT).as_posix(),
                "mcgeary_utr_disjoint_indices_path": mc_disj_path.relative_to(PROJECT_ROOT).as_posix(),
                **{k: v.relative_to(PROJECT_ROOT).as_posix() for k, v in list_paths.items()},
            }
        )
        STAGE2_SPLIT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        check_stage2_leakage(root=PROJECT_ROOT, manifest_path=STAGE2_SPLIT_MANIFEST)

    return manifest, df_ag, df_mc, train_indices, val_indices, mc_disjoint_indices


def _load_list_from_manifest(root: Path, manifest: dict, key: str) -> list[str]:
    if key in manifest and isinstance(manifest[key], list):
        return [str(x) for x in manifest[key]]
    p_key = f"{key}_path"
    assert p_key in manifest, f"Missing {key} or {p_key} in Stage 2 split manifest"
    return [str(x) for x in json.loads((root / manifest[p_key]).read_text(encoding="utf-8"))]


def check_stage2_leakage(
    root: Path | None = None,
    manifest_path: Path | None = None,
) -> dict:
    """Assert zero leakage across Agarwal2015 train/val and McGeary2019 test & utr_disjoint."""
    if root is None:
        root = PROJECT_ROOT
    if manifest_path is None:
        manifest_path = STAGE2_SPLIT_MANIFEST

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tr_idx = set(np.load(root / manifest["train_indices_path"]).tolist())
    va_idx = set(np.load(root / manifest["val_indices_path"]).tolist())
    mc_disj_idx = np.load(root / manifest["mcgeary_utr_disjoint_indices_path"])

    assert len(tr_idx) > 0 and len(va_idx) > 0, "Empty Stage 2 train or val index set"
    assert not (tr_idx & va_idx), f"Stage 2 train/val index overlap: {len(tr_idx & va_idx)}"

    tr_mir = {canonicalize_mirna_id(x) for x in _load_list_from_manifest(root, manifest, "agarwal_train_mirnas")}
    va_mir = {canonicalize_mirna_id(x) for x in _load_list_from_manifest(root, manifest, "agarwal_val_mirnas")}
    tr_ref = {normalize_refseq(x) for x in _load_list_from_manifest(root, manifest, "agarwal_train_refseqs")}
    va_ref = {normalize_refseq(x) for x in _load_list_from_manifest(root, manifest, "agarwal_val_refseqs")}
    tr_utr = {normalize_rna(x) for x in _load_list_from_manifest(root, manifest, "agarwal_train_utrs")}
    va_utr = {normalize_rna(x) for x in _load_list_from_manifest(root, manifest, "agarwal_val_utrs")}
    tr_seed = {normalize_rna(x) for x in _load_list_from_manifest(root, manifest, "agarwal_train_seeds")}
    va_seed = {normalize_rna(x) for x in _load_list_from_manifest(root, manifest, "agarwal_val_seeds")}

    assert not (tr_mir & va_mir), "Stage 2 internal miRNA overlap"
    assert not (tr_ref & va_ref), "Stage 2 internal RefSeq overlap"
    assert not (tr_utr & va_utr), "Stage 2 internal UTR overlap"
    assert not (tr_seed & va_seed), "Stage 2 internal seed overlap"

    df_mc = pd.read_csv(MCGEARY_TEST_TSV, sep="\t", usecols=["RefSeq_ID", "miRNA", "miRNA_sequence", "UTR_sequence"])
    mc_mir = {canonicalize_mirna_id(x) for x in df_mc["miRNA"]}
    mc_seed = {s for s in (extract_7mer_m8_seed(x) for x in df_mc["miRNA_sequence"]) if s}
    assert not ((tr_mir | va_mir) & mc_mir), "Agarwal vs McGeary miRNA overlap"
    assert not ((tr_seed | va_seed) & mc_seed), "Agarwal vs McGeary seed overlap"

    sub_disj = df_mc.iloc[mc_disj_idx]
    sub_ref = {normalize_refseq(x) for x in sub_disj["RefSeq_ID"]}
    sub_utr = {normalize_rna(x) for x in sub_disj["UTR_sequence"]}
    ref_ov = len(sub_ref & (tr_ref | va_ref))
    utr_ov = len(sub_utr & (tr_utr | va_utr))
    assert ref_ov == 0, f"utr_disjoint RefSeq overlap={ref_ov}"
    assert utr_ov == 0, f"utr_disjoint UTR overlap={utr_ov}"

    return {
        "train_val_index_overlap": 0,
        "internal_mirna_overlap": 0,
        "internal_seed_overlap": 0,
        "internal_refseq_overlap": 0,
        "internal_utr_overlap": 0,
        "mcgeary_mirna_overlap": 0,
        "mcgeary_seed_overlap": 0,
        "mcgeary_utr_disjoint_refseq_overlap": ref_ov,
        "mcgeary_utr_disjoint_utr_overlap": utr_ov,
        "n_mcgeary_utr_disjoint": int(len(sub_disj)),
    }
