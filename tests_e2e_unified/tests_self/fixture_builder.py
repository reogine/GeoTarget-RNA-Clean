"""Synthetic isolated workspace fixture builder for tests_self."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from tests_e2e_unified.common import compute_ece


def build_minimal_pdf_with_objstm(pages: int = 2, stream_text: str = "(Hello Cleanroom) Tj") -> bytes:
    """Construct a valid PDF 1.5 binary with zlib-compressed /ObjStm containing /Type /Page objects."""
    objstm_inner = "\n".join("<< /Type /Page /MediaBox [0 0 612 792] >>" for _ in range(pages))
    comp_objstm = zlib.compress(objstm_inner.encode("latin-1"))
    comp_content = zlib.compress(f"BT /F1 12 Tf 72 720 Td {stream_text} ET".encode("latin-1"))
    pdf = (
        b"%PDF-1.5\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Count " + str(pages).encode("ascii") + b" >>\nendobj\n"
        b"3 0 obj\n<< /Type /ObjStm /Filter /FlateDecode /Length "
        + str(len(comp_objstm)).encode("ascii")
        + b" >>\nstream\n"
        + comp_objstm
        + b"\nendstream\nendobj\n"
        b"4 0 obj\n<< /Filter /FlateDecode /Length "
        + str(len(comp_content)).encode("ascii")
        + b" >>\nstream\n"
        + comp_content
        + b"\nendstream\nendobj\n"
        b"xref\n0 5\n0000000000 65535 f \ntrailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n"
    )
    return pdf


def write_latex_doc_fixture(
    doc_dir: Path, pages: int = 2, metric_val: str = "0.8750", fig_rel: str = "../figures/fig1.pdf"
) -> None:
    doc_dir.mkdir(parents=True, exist_ok=True)
    pdf_bytes = build_minimal_pdf_with_objstm(pages=pages)
    (doc_dir / "main.pdf").write_bytes(pdf_bytes)

    (doc_dir / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\usepackage{graphicx}\n"
        "\\begin{document}\n"
        "\\section{Introduction}\\label{sec:intro}\n"
        "See Table~\\ref{tab:res} and \\cite{bartel2018,mirbind2_2026}.\n"
        "\\begin{table}[t]\n"
        "\\caption{Unified Stage 1 Benchmark Results}\\label{tab:res}\n"
        "\\begin{tabular}{lc}\n"
        "Model & APS \\\\\n"
        f"NoGraph & \\textbf{{{metric_val}}} \\\\\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
        f"\\includegraphics{{{fig_rel}}}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    (doc_dir / "references.bib").write_text(
        "@article{bartel2018,\n  author={Bartel, D. P.},\n  title={Metazoan MicroRNAs},\n  year={2018},\n  doi={10.1016/j.cell.2018.03.006}\n}\n"
        "@article{mirbind2_2026,\n  author={Author, A.},\n  title={miRBind2},\n  year={2026},\n  doi={10.1000/mirbind2}\n}\n",
        encoding="utf-8",
    )
    (doc_dir / "main.aux").write_text(
        "\\relax\n"
        "\\citation{bartel2018,mirbind2_2026}\n"
        "\\bibcite{bartel2018}{1}\n"
        "\\bibcite{mirbind2_2026}{2}\n"
        "\\newlabel{sec:intro}{{1}{1}}\n"
        "\\newlabel{tab:res}{{1}{1}}\n",
        encoding="utf-8",
    )
    (doc_dir / "main.bbl").write_text(
        "\\begin{thebibliography}{2}\n"
        "\\bibitem{bartel2018} Bartel (2018).\n"
        "\\bibitem{mirbind2_2026} Author (2026).\n"
        "\\end{thebibliography}\n",
        encoding="utf-8",
    )
    (doc_dir / "main.blg").write_text(
        "This is BibTeX, Version 0.99d (TeX Live 2022)\n"
        "Database file #1: references.bib\n"
        "You've used 2 entries,\n"
        "warning$ -- 0\n",
        encoding="utf-8",
    )
    (doc_dir / "main.log").write_text(
        "This is pdfTeX, Version 3.141592653 (TeX Live 2022)\n"
        f"Output written on main.pdf ({pages} pages, {len(pdf_bytes)} bytes).\n",
        encoding="utf-8",
    )


def create_clean_synthetic_workspace(root: Path) -> None:
    """Create a complete, self-consistent synthetic workspace passing Tiers 1-4."""
    # 1. Gate scripts
    clean_dir = root / "cleanroom_thesis_pipeline"
    clean_dir.mkdir(parents=True, exist_ok=True)
    (clean_dir / "verify_cleanroom.py").write_text(
        'print("GATE STATUS: PASS (EXIT 0)")\n', encoding="utf-8"
    )

    bundle_dir = root / "thesis_handoff_bundle/scripts"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "verify_benchmark_gate.py").write_text(
        'print("GATE STATUS: PASS (EXIT 0)")\n', encoding="utf-8"
    )

    # 2. Audit deliverables
    audit_dir = root / "deliverables_unified/audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "WORKSPACE_TRACEABILITY_INVENTORY.md").write_text(
        "# Workspace Traceability Inventory\n"
        "- cleanroom_thesis_pipeline\n"
        "- GeneExpression_Repression_Experiment\n"
        "- unified_cleanroom\n"
        "- GeoTarget-RNA\n"
        "- Experimentation_MultiOmics\n",
        encoding="utf-8",
    )
    (audit_dir / "DISCREPANCY_LEDGER.md").write_text(
        "# Discrepancy Ledger\n"
        "D1 D2 D3 D4 D5 D6 D7 documented against raw code and logs.\n",
        encoding="utf-8",
    )
    (audit_dir / "REFRAMING_AND_UNIFIED_SPEC.md").write_text(
        "# Reframing and Unified Spec\nEmpirically grounded specification.\n",
        encoding="utf-8",
    )
    bib_entries = []
    for i in range(1, 11):
        bib_entries.append(
            f"@article{{ref{i},\n  author={{Author {i}}},\n  title={{Title {i}}},\n  year={{202{i % 6}}},\n  doi={{10.1000/ref{i}}}\n}}"
        )
    bib_entries.append(
        "@misc{mirbench_zenodo_20540907,\n  author={Sammut, S.},\n  title={miRBench datasets},\n  doi={10.5281/zenodo.20540907},\n  url={https://zenodo.org/records/20540907}\n}"
    )
    (audit_dir / "references_verified.bib").write_text("\n".join(bib_entries) + "\n", encoding="utf-8")

    # 3. unified_cleanroom package & clean code
    uc_dir = root / "unified_cleanroom"
    for sub in ("data", "models", "train", "eval", "outputs/stage1/checkpoints", "outputs/stage2/checkpoints"):
        (uc_dir / sub).mkdir(parents=True, exist_ok=True)
    (uc_dir / "__init__.py").write_text('"""Unified cleanroom package."""\n', encoding="utf-8")
    (uc_dir / "data/features.py").write_text(
        "import numpy as np\n\n"
        "def rev_comp(seq: str) -> str:\n"
        "    return seq[::-1]\n\n"
        "def extract_extra_8d(m_raw: str, p22: np.ndarray) -> tuple[str, str, np.ndarray]:\n"
        "    p22[:, 20:22] = 0.0\n"
        "    rc_cent = rev_comp(m_raw[8:12])\n"
        "    rc_supp = rev_comp(m_raw[12:17])\n"
        "    return rc_cent, rc_supp, p22\n",
        encoding="utf-8",
    )
    (uc_dir / "models/duplex.py").write_text("class DualGeometryCNN:\n    pass\n", encoding="utf-8")
    (uc_dir / "train/trainer.py").write_text("def train_model(seed: int = 42) -> int:\n    return seed\n", encoding="utf-8")
    (uc_dir / "eval/metrics.py").write_text("def summarize() -> dict:\n    return {}\n", encoding="utf-8")
    (uc_dir / "verify_unified_pipeline.py").write_text('print("UNIFIED GATE: PASS")\n', encoding="utf-8")

    # Stage 1 synthetic predictions & metrics (primary + ablations + baselines)
    y1 = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=int)
    p1 = np.array([0.92, 0.10, 0.85, 0.20, 0.88, 0.15, 0.78, 0.30, 0.91, 0.12, 0.83, 0.25], dtype=float)
    rp1 = np.clip(p1 + 0.03, 0.01, 0.99)
    s1_models = {
        "NoGraph": p1,
        "DuplexOnly": np.clip(p1 - 0.03, 0.01, 0.99),
        "NoPhysics": np.clip(p1 - 0.02, 0.01, 0.99),
        "FixedTeacher30D": np.clip(p1 - 0.01, 0.01, 0.99),
        "CanonicalSeed": np.clip(p1 - 0.08, 0.01, 0.99),
        "ViennaRNA_RNAduplex": np.clip(p1 - 0.06, 0.01, 0.99),
        "Physics6D_XGB": np.clip(p1 - 0.05, 0.01, 0.99),
        "miRBind2": np.clip(p1 - 0.02, 0.01, 0.99),
        "miRBenchCNN": np.clip(p1 - 0.04, 0.01, 0.99),
    }
    s1_data: dict[str, object] = {
        "dataset": ["AGO2_eCLIP_Manakov2022_leftout"] * 8 + ["AGO2_eCLIP_Klimentova2022_test"] * 4,
        "miRNA": ["UAAAGUGC"] * 8 + ["CAGUGCAA"] * 4,
        "target": [f"AUGC{i:04d}UUUU" for i in range(12)],
        "label": y1,
        "seed_type": ["1_8mer"] * 6 + ["5_Non_Canonical"] * 6,
        "is_target_disjoint_from_train": [True] * 10 + [False] * 2,
        "raw_prob_NoGraph": rp1,
    }
    for mname, parr in s1_models.items():
        s1_data[f"prob_{mname}"] = parr
    df1 = pd.DataFrame(s1_data)
    df1.to_parquet(uc_dir / "outputs/stage1/stage1_predictions.parquet", index=False)

    def _s1_dict(sub_df: pd.DataFrame, mname: str) -> dict[str, float]:
        yy = sub_df["label"].to_numpy(dtype=int)
        pp = sub_df[f"prob_{mname}"].to_numpy(dtype=float)
        d = {
            "aps": float(average_precision_score(yy, pp)),
            "auroc": float(roc_auc_score(yy, pp)),
            "mcc": float(matthews_corrcoef(yy, (pp >= 0.5).astype(int))),
            "brier": float(brier_score_loss(yy, pp)),
            "ece": float(compute_ece(yy, pp, n_bins=10)),
        }
        raw_col = f"raw_prob_{mname}"
        if raw_col in sub_df.columns:
            rr = sub_df[raw_col].to_numpy(dtype=float)
            d["raw_brier"] = float(brier_score_loss(yy, rr))
            d["raw_ece"] = float(compute_ece(yy, rr, n_bins=10))
        return d

    man_sub = df1[df1["dataset"] == "AGO2_eCLIP_Manakov2022_leftout"]
    klim_sub = df1[df1["dataset"] == "AGO2_eCLIP_Klimentova2022_test"]
    s1_man = {mname: _s1_dict(man_sub, mname) for mname in s1_models}
    s1_klim = {mname: _s1_dict(klim_sub, mname) for mname in s1_models}
    s1_metrics = {
        "cohorts": {
            "AGO2_eCLIP_Manakov2022_leftout": s1_man,
            "AGO2_eCLIP_Klimentova2022_test": s1_klim,
        }
    }
    (uc_dir / "outputs/stage1/stage1_metrics.json").write_text(json.dumps(s1_metrics, indent=2), encoding="utf-8")
    (uc_dir / "outputs/stage1/stage1_bootstrap.json").write_text(
        json.dumps(
            {
                "bootstrap": {"B": 2000, "ci_level": 0.95},
                "tost": {"margin": 0.01, "p_value": 0.0015},
                "holm": {"adjusted_p_values": {"NoGraph_vs_DuplexOnly": 0.02}},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (uc_dir / "outputs/stage1/stage1_error_analysis.json").write_text(
        json.dumps(
            {
                "seed_strata": {"1_8mer": {"n": 6, "aps": 0.91}, "5_Non_Canonical": {"n": 6, "aps": 0.78}},
                "klimentova_seen_mirna": {"seen_frac": 0.96},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (uc_dir / "outputs/stage1/stage1_split_manifest.json").write_text(
        json.dumps(
            {
                "train_indices": [0, 1, 2, 3],
                "val_indices": [4, 5],
                "test_indices": [6, 7],
                "train_mirnas": ["GCUACUGA"],
                "train_gene_clusters": ["GC_1"],
                "val_disjoint_gene_clusters": ["GC_2"],
                "train_seeds": ["CUACUGA"],
                "val_disjoint_seeds": ["GGGGGGG"],
                "train_targets": ["AUGC0010UUUU", "AUGC0011UUUU"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ckpt1_42 = uc_dir / "outputs/stage1/checkpoints/nograph_seed42.pt"
    ckpt1_43 = uc_dir / "outputs/stage1/checkpoints/nograph_seed43.pt"
    ckpt1_42.write_bytes(b"ckpt1_42")
    ckpt1_43.write_bytes(b"ckpt1_43")
    (uc_dir / "outputs/stage1/checkpoints/manifest.json").write_text(
        json.dumps(
            {
                "checkpoints": {
                    "nograph_seed42.pt": {"sha256": hashlib.sha256(b"ckpt1_42").hexdigest()},
                    "nograph_seed43.pt": {"sha256": hashlib.sha256(b"ckpt1_43").hexdigest()},
                }
            }
        ),
        encoding="utf-8",
    )

    # Stage 2 synthetic predictions & metrics (including legitimate NaNs on ~is_ts_aligned for TargetScan_8)
    y2 = np.array([-0.40, -0.25, -0.02, 0.15, -0.35, -0.18, 0.05, 0.22], dtype=float)
    pred2 = np.array([-0.38, -0.20, -0.01, 0.12, -0.30, -0.15, 0.02, 0.19], dtype=float)
    mirb2 = np.array([-0.34, -0.18, 0.00, 0.11, -0.27, -0.12, 0.03, 0.17], dtype=float)
    can2 = np.array([-0.25, -0.10, 0.01, 0.08, -0.20, -0.08, 0.04, 0.14], dtype=float)
    ts2 = np.array([-0.30, -0.15, 0.01, 0.10, -0.25, -0.10, np.nan, np.nan], dtype=float)
    df2 = pd.DataFrame(
        {
            "miRNA": ["UAAAGUGCU"] * 4 + ["UCGUGACUU"] * 4,
            "RefSeq_ID": [f"NM_100{i}" for i in range(8)],
            "UTR_sequence": [f"AUGCGG{i}UUUU" for i in range(8)],
            "log2fc": y2,
            "is_ts_aligned": [True] * 6 + [False] * 2,
            "is_canonical": [True, True, True, False, False, False, False, False],
            "is_non_canonical": [False, False, False, True, True, True, False, False],
            "is_utr_disjoint": [True, False, True, False, True, False, True, False],
            "GeoTarget_3UTR": pred2,
            "miRBind2_3UTR": mirb2,
            "CanonicalSeed": can2,
            "TargetScan_8": ts2,
        }
    )
    df2.to_parquet(uc_dir / "outputs/stage2/stage2_predictions.parquet", index=False)

    def _s2_dict(sub_df: pd.DataFrame, col: str) -> dict[str, float]:
        yy = sub_df["log2fc"].to_numpy(dtype=float)
        pp = sub_df[col].to_numpy(dtype=float)
        yb = (yy < -0.05).astype(int)
        return {
            "pearson_r": float(pearsonr(yy, pp)[0]),
            "spearman_rho": float(spearmanr(yy, pp)[0]),
            "r2": float(r2_score(yy, pp)),
            "rmse": float(math.sqrt(mean_squared_error(yy, pp))),
            "mae": float(mean_absolute_error(yy, pp)),
            "binary_repression_auroc": float(roc_auc_score(yb, -pp)),
            "binary_repression_ap": float(average_precision_score(yb, -pp)),
            "n_samples": float(len(sub_df)),
        }

    s2_full = {
        "GeoTarget_3UTR": _s2_dict(df2, "GeoTarget_3UTR"),
        "miRBind2_3UTR": _s2_dict(df2, "miRBind2_3UTR"),
        "CanonicalSeed": _s2_dict(df2, "CanonicalSeed"),
    }
    ts_df = df2[df2["is_ts_aligned"]]
    s2_ts = {
        "GeoTarget_3UTR": _s2_dict(ts_df, "GeoTarget_3UTR"),
        "miRBind2_3UTR": _s2_dict(ts_df, "miRBind2_3UTR"),
        "TargetScan_8": _s2_dict(ts_df, "TargetScan_8"),
    }
    can_df = df2[df2["is_canonical"]]
    s2_can = {
        "GeoTarget_3UTR": _s2_dict(can_df, "GeoTarget_3UTR"),
        "TargetScan_8": _s2_dict(can_df, "TargetScan_8"),
    }
    noncan_df = df2[df2["is_non_canonical"]]
    s2_noncan = {
        "GeoTarget_3UTR": _s2_dict(noncan_df, "GeoTarget_3UTR"),
        "TargetScan_8": _s2_dict(noncan_df, "TargetScan_8"),
    }
    disj_df = df2[df2["is_utr_disjoint"]]
    s2_disj = {
        "GeoTarget_3UTR": _s2_dict(disj_df, "GeoTarget_3UTR"),
        "TargetScan_8": _s2_dict(disj_df[disj_df["is_ts_aligned"]], "TargetScan_8"),
    }
    (uc_dir / "outputs/stage2/stage2_metrics.json").write_text(
        json.dumps(
            {
                "cohorts": {
                    "full": s2_full,
                    "ts_aligned": s2_ts,
                    "canonical": s2_can,
                    "non_canonical": s2_noncan,
                    "utr_disjoint": s2_disj,
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (uc_dir / "outputs/stage2/stage2_utr_disjoint.json").write_text(
        json.dumps({"refseq_overlap": 0, "utr_overlap": 0, "models": s2_disj}, indent=2), encoding="utf-8"
    )
    pm = {
        "UAAAGUGCU": {"GeoTarget_3UTR": _s2_dict(df2[df2["miRNA"] == "UAAAGUGCU"], "GeoTarget_3UTR")},
        "UCGUGACUU": {"GeoTarget_3UTR": _s2_dict(df2[df2["miRNA"] == "UCGUGACUU"], "GeoTarget_3UTR")},
    }
    (uc_dir / "outputs/stage2/stage2_per_mirna.json").write_text(json.dumps(pm, indent=2), encoding="utf-8")
    (uc_dir / "outputs/stage2/stage2_split_manifest.json").write_text(
        json.dumps(
            {
                "agarwal_train_mirnas": ["AGCUAGCUAG"],
                "agarwal_val_mirnas": ["CCCCCCCCCC"],
                "agarwal_train_refseqs": ["NM_0001", "NM_1001"],
                "agarwal_val_refseqs": ["NM_0002", "NM_1003"],
                "agarwal_train_utrs": ["AUGCGG1UUUU"],
                "agarwal_val_utrs": ["AUGCGG3UUUU"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ckpt2 = uc_dir / "outputs/stage2/checkpoints/s2_seed42.pt"
    ckpt2.write_bytes(b"ckpt2")
    (uc_dir / "outputs/stage2/checkpoints/manifest.json").write_text(
        json.dumps({"checkpoints": {"s2_seed42.pt": {"sha256": hashlib.sha256(b"ckpt2").hexdigest()}}}),
        encoding="utf-8",
    )

    # 4. Blueprint, figures, tables, paper, thesis
    fig_dir = root / "deliverables_unified/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    (fig_dir / "fig1.pdf").write_bytes(build_minimal_pdf_with_objstm(pages=1, stream_text="(Fig1) Tj"))

    tbl_dir = root / "deliverables_unified/tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    aps_val_str = f"{s1_man['NoGraph']['aps']:.4f}"
    r_val_str = f"{s2_full['GeoTarget_3UTR']['pearson_r']:.4f}"
    (tbl_dir / "tab1.tex").write_text(
        "\\begin{tabular}{lc}\n"
        "Metric & Value \\\\\n"
        f"Stage1 APS & {aps_val_str} \\\\\n"
        f"Stage2 r & {r_val_str} \\\\\n"
        "\\end{tabular}\n",
        encoding="utf-8",
    )

    bp_dir = root / "deliverables_unified/blueprint"
    bp_dir.mkdir(parents=True, exist_ok=True)
    (bp_dir / "PAPER_BLUEPRINT.md").write_text(
        f"# Paper Blueprint\nStage 1 Manakov NoGraph APS = {aps_val_str}. Stage 2 Pearson r = {r_val_str}.\n",
        encoding="utf-8",
    )
    with (bp_dir / "EVIDENCE_PROVENANCE_MATRIX.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "claim_id",
                "deliverable",
                "location",
                "metric_name",
                "reported_value",
                "precision_dp",
                "source_artifact",
                "source_key",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "claim_id": "CLM_001",
                "deliverable": "blueprint|paper|thesis",
                "location": "Table 1",
                "metric_name": "aps",
                "reported_value": aps_val_str,
                "precision_dp": "4",
                "source_artifact": "unified_cleanroom/outputs/stage1/stage1_metrics.json",
                "source_key": "cohorts.AGO2_eCLIP_Manakov2022_leftout.NoGraph.aps",
            }
        )
        w.writerow(
            {
                "claim_id": "CLM_002",
                "deliverable": "blueprint|paper|thesis",
                "location": "Table 1",
                "metric_name": "pearson_r",
                "reported_value": r_val_str,
                "precision_dp": "4",
                "source_artifact": "unified_cleanroom/outputs/stage2/stage2_metrics.json",
                "source_key": "cohorts.full.GeoTarget_3UTR.pearson_r",
            }
        )

    write_latex_doc_fixture(root / "deliverables_unified/paper", pages=2, metric_val=aps_val_str)
    write_latex_doc_fixture(root / "deliverables_unified/thesis", pages=3, metric_val=aps_val_str)
    for d in ("paper", "thesis"):
        p = root / f"deliverables_unified/{d}/main.tex"
        p.write_text(
            p.read_text(encoding="utf-8").replace("\\end{document}", f"Stage 2 $r = {r_val_str}$.\n\\end{{document}}"),
            encoding="utf-8",
        )
