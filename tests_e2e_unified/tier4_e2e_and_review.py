"""Tier 4 E2E Checks: Unified Pipeline Gate Execution & Peer-Review Readiness Audit."""
from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path

from tests_e2e_unified.common import (
    CheckResult,
    make_missing_result,
    require_paths,
    run_subprocess_check,
)
from tests_e2e_unified.tier1_gates_and_structure import (
    check_t1_1_sealed_cleanroom_gate,
    check_t1_2_sealed_bundle_gate,
)
from tests_e2e_unified.tier2_forensics_and_metrics import _check_stage1_required_models
from tests_e2e_unified.tier3_docs_and_consistency import (
    SECONDARY_NARRATIVES,
    check_t3_1_latex_and_pdf_integrity,
    check_t3_2_legacy_myth_quarantine,
    check_t3_3_cross_artifact_consistency,
)


def check_t4_1_unified_pipeline_e2e_gate(root: Path, strict: bool = False) -> CheckResult:
    """T4.1: Execute unified_cleanroom/verify_unified_pipeline.py and verify sealed legacy gates remain EXIT 0."""
    check_id = "T4.1_unified_pipeline_e2e_gate"
    req = [
        "unified_cleanroom/verify_unified_pipeline.py",
        "cleanroom_thesis_pipeline/verify_cleanroom.py",
        "thesis_handoff_bundle/scripts/verify_benchmark_gate.py",
    ]
    ok, missing = require_paths(root, req)
    if not ok:
        return make_missing_result(check_id, 4, missing)

    rc, out, err, elapsed = run_subprocess_check(
        [sys.executable, "unified_cleanroom/verify_unified_pipeline.py"],
        cwd=root,
        timeout=180,
    )
    if rc != 0:
        tail = (out + "\n" + err).strip().splitlines()[-12:]
        return CheckResult(
            check_id=check_id,
            tier=4,
            status="FAIL",
            summary=f"unified_cleanroom/verify_unified_pipeline.py failed (exit={rc})",
            details=tail,
            elapsed_sec=elapsed,
        )

    r1 = check_t1_1_sealed_cleanroom_gate(root, strict=strict)
    r2 = check_t1_2_sealed_bundle_gate(root, strict=strict)
    total_elapsed = elapsed + r1.elapsed_sec + r2.elapsed_sec
    sub_fails = [r for r in (r1, r2) if r.status != "PASS"]
    if sub_fails:
        return CheckResult(
            check_id=check_id,
            tier=4,
            status="FAIL",
            summary="Sealed legacy gate regression detected alongside unified pipeline",
            details=[f"{r.check_id}: {r.summary}" for r in sub_fails],
            elapsed_sec=total_elapsed,
        )

    return CheckResult(
        check_id=check_id,
        tier=4,
        status="PASS",
        summary="unified_cleanroom/verify_unified_pipeline.py AND both sealed legacy gates passed (EXIT 0)",
        elapsed_sec=total_elapsed,
    )


def check_t4_2_peer_review_readiness_audit(root: Path, strict: bool = False) -> CheckResult:
    """T4.2: Audit ORIGINAL_REQUEST.md 4 Acceptance Criteria across audit, pipeline, blueprint, paper, thesis."""
    t0 = time.monotonic()
    check_id = "T4.2_peer_review_readiness_audit"

    req = [
        "deliverables_unified/audit/WORKSPACE_TRACEABILITY_INVENTORY.md",
        "deliverables_unified/audit/DISCREPANCY_LEDGER.md",
        "deliverables_unified/audit/REFRAMING_AND_UNIFIED_SPEC.md",
        "deliverables_unified/audit/references_verified.bib",
        "unified_cleanroom/outputs/stage1/stage1_metrics.json",
        "unified_cleanroom/outputs/stage1/stage1_bootstrap.json",
        "unified_cleanroom/outputs/stage1/stage1_error_analysis.json",
        "unified_cleanroom/outputs/stage2/stage2_metrics.json",
        "unified_cleanroom/outputs/stage2/stage2_utr_disjoint.json",
        "deliverables_unified/blueprint/PAPER_BLUEPRINT.md",
        "deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv",
        "deliverables_unified/paper/main.tex",
        "deliverables_unified/paper/main.pdf",
        "deliverables_unified/thesis/main.tex",
        "deliverables_unified/thesis/main.pdf",
    ]
    ok, missing = require_paths(root, req)
    if not ok:
        return make_missing_result(check_id, 4, missing, elapsed_sec=time.monotonic() - t0)

    issues: list[str] = []

    # Criterion 1: Traceability & Framing
    inv_text = (root / "deliverables_unified/audit/WORKSPACE_TRACEABILITY_INVENTORY.md").read_text(
        encoding="utf-8", errors="replace"
    )
    expected_dirs = (
        "cleanroom_thesis_pipeline",
        "GeneExpression_Repression_Experiment",
        "unified_cleanroom",
        "GeoTarget-RNA",
        "Experimentation",
    )
    missing_dirs = [d for d in expected_dirs if d not in inv_text]
    if missing_dirs:
        issues.append(f"Criterion 1: Traceability inventory omits workspace directories: {', '.join(missing_dirs)}")

    bib_text = (root / "deliverables_unified/audit/references_verified.bib").read_text(
        encoding="utf-8", errors="replace"
    )
    if not re.search(r"\b(doi|pmid|url)\s*=", bib_text, re.IGNORECASE):
        issues.append("Criterion 1: references_verified.bib lacks DOI/PMID/URL verification metadata")

    # Criterion 2: Rigorous statistical testing, ablations, & baselines in Stage 1 & Stage 2 outputs
    try:
        s1_met = json.loads(
            (root / "unified_cleanroom/outputs/stage1/stage1_metrics.json").read_text(encoding="utf-8")
        )
        s1_cohorts = s1_met.get("cohorts", s1_met) if isinstance(s1_met, dict) else {}
        if not isinstance(s1_cohorts, dict) or not s1_cohorts:
            issues.append("Criterion 2: stage1_metrics.json lacks cohorts mapping")
        else:
            for msg in _check_stage1_required_models(s1_cohorts):
                issues.append(f"Criterion 2: {msg}")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        issues.append(f"Criterion 2: stage1_metrics.json invalid JSON: {exc}")

    try:
        s1_boot = json.loads(
            (root / "unified_cleanroom/outputs/stage1/stage1_bootstrap.json").read_text(encoding="utf-8")
        )
        s1_boot_txt = json.dumps(s1_boot).lower()
        has_tost = "tost" in s1_boot_txt
        has_holm = "holm" in s1_boot_txt
        has_boot = "bootstrap" in s1_boot_txt or (
            isinstance(s1_boot, dict) and any(
                k.lower() in ("b", "n_bootstrap", "num_bootstrap") and isinstance(v, (int, float)) and v >= 2000
                for k, v in s1_boot.items()
            )
        )
        missing_stat = [name for name, ok_flag in (("tost", has_tost), ("holm", has_holm), ("bootstrap/B>=2000", has_boot)) if not ok_flag]
        if missing_stat:
            issues.append(
                f"Criterion 2: stage1_bootstrap.json missing required statistical fields: {', '.join(missing_stat)}"
            )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        issues.append(f"Criterion 2: stage1_bootstrap.json invalid JSON: {exc}")

    try:
        s1_err = json.loads(
            (root / "unified_cleanroom/outputs/stage1/stage1_error_analysis.json").read_text(encoding="utf-8")
        )
        s1_err_txt = json.dumps(s1_err).lower()
        has_seed_strata = any(tok in s1_err_txt for tok in ("seed_strat", "seed_type", "1_8mer", "7mer", "non_canonical"))
        has_klim_seen = "klimentova" in s1_err_txt and any(tok in s1_err_txt for tok in ("seen", "mirna"))
        if not has_seed_strata:
            issues.append("Criterion 2: stage1_error_analysis.json missing seed-stratum breakdown fields")
        if not has_klim_seen:
            issues.append("Criterion 2: stage1_error_analysis.json missing Klimentova seen-miRNA analysis fields")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        issues.append(f"Criterion 2: stage1_error_analysis.json invalid JSON: {exc}")

    try:
        s2_met = json.loads(
            (root / "unified_cleanroom/outputs/stage2/stage2_metrics.json").read_text(encoding="utf-8")
        )
        s2_cohorts = s2_met.get("cohorts", s2_met) if isinstance(s2_met, dict) else {}
        if not isinstance(s2_cohorts, dict) or not s2_cohorts:
            issues.append("Criterion 2: stage2_metrics.json lacks cohorts mapping")
        else:
            s2_models: set[str] = set()
            for cmap in s2_cohorts.values():
                if isinstance(cmap, dict):
                    for mname, mval in cmap.items():
                        if (
                            isinstance(mval, dict)
                            and not mval.get("excluded")
                            and any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in mval.values())
                        ):
                            s2_models.add(str(mname).lower())
            missing_s2 = [
                b for b in ("geotarget", "targetscan", "mirbind", "canonical")
                if not any(b in m for m in s2_models)
            ]
            if missing_s2:
                issues.append(
                    f"Criterion 2: stage2_metrics.json missing required model/baseline entries in cohorts: {', '.join(missing_s2)}"
                )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        issues.append(f"Criterion 2: stage2_metrics.json invalid JSON: {exc}")

    # Criterion 3 & 4: Clean PDF compilation, quarantine, and provenance free of secondary narrative reliance
    r_pdf = check_t3_1_latex_and_pdf_integrity(root, strict=strict)
    if r_pdf.status != "PASS":
        issues.append(f"Criterion 3: {r_pdf.summary}")
        issues.extend(r_pdf.details[:4])

    r_myth = check_t3_2_legacy_myth_quarantine(root, strict=strict)
    if r_myth.status != "PASS":
        issues.append(f"Criterion 4: {r_myth.summary}")
        issues.extend(r_myth.details[:4])

    r_prov = check_t3_3_cross_artifact_consistency(root, strict=strict)
    if r_prov.status != "PASS":
        issues.append(f"Criterion 4: {r_prov.summary}")
        issues.extend(r_prov.details[:4])

    # Explicit secondary-narrative primary-source ban check in provenance CSV
    prov_path = root / "deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv"
    with prov_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            src = row.get("source_artifact", "")
            if any(sec in src for sec in SECONDARY_NARRATIVES):
                issues.append(f"Criterion 4: Provenance row {row.get('claim_id')} cites forbidden summary '{src}'")

    elapsed = time.monotonic() - t0
    if issues:
        return CheckResult(
            check_id=check_id,
            tier=4,
            status="FAIL",
            summary=f"Peer-review readiness audit failed ({len(issues)} issue(s))",
            details=issues,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=4,
        status="PASS",
        summary="All 4 ORIGINAL_REQUEST.md acceptance criteria satisfied (traceability, rigor, PDFs, grounded provenance)",
        elapsed_sec=elapsed,
    )


def run_tier4(root: Path, strict: bool = False) -> list[CheckResult]:
    return [
        check_t4_1_unified_pipeline_e2e_gate(root, strict=strict),
        check_t4_2_peer_review_readiness_audit(root, strict=strict),
    ]
