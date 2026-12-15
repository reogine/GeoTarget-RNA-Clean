"""Tier 1 E2E Checks: Sealed Verification Gates & Deliverables Structural Completeness."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from tests_e2e_unified.common import (
    CheckResult,
    make_missing_result,
    parse_bibtex_entries,
    require_paths,
    run_subprocess_check,
)


def check_t1_1_sealed_cleanroom_gate(root: Path, strict: bool = False) -> CheckResult:
    """T1.1: Execute cleanroom_thesis_pipeline/verify_cleanroom.py and assert GATE STATUS: PASS."""
    check_id = "T1.1_sealed_cleanroom_gate"
    script_rel = "cleanroom_thesis_pipeline/verify_cleanroom.py"
    ok, missing = require_paths(root, [script_rel])
    if not ok:
        return make_missing_result(check_id, 1, missing)

    rc, out, err, elapsed = run_subprocess_check(
        [sys.executable, script_rel], cwd=root, timeout=120
    )
    if rc != 0 or "GATE STATUS: PASS" not in out:
        tail = (out + "\n" + err).strip().splitlines()[-10:]
        return CheckResult(
            check_id=check_id,
            tier=1,
            status="FAIL",
            summary=f"Sealed cleanroom gate failed (exit={rc})",
            details=tail,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=1,
        status="PASS",
        summary="cleanroom_thesis_pipeline/verify_cleanroom.py passed (EXIT 0, GATE STATUS: PASS)",
        elapsed_sec=elapsed,
    )


def check_t1_2_sealed_bundle_gate(root: Path, strict: bool = False) -> CheckResult:
    """T1.2: Execute thesis_handoff_bundle/scripts/verify_benchmark_gate.py --bundle-only."""
    check_id = "T1.2_sealed_bundle_gate"
    script_rel = "thesis_handoff_bundle/scripts/verify_benchmark_gate.py"
    ok, missing = require_paths(root, [script_rel])
    if not ok:
        return make_missing_result(check_id, 1, missing)

    rc, out, err, elapsed = run_subprocess_check(
        [sys.executable, script_rel, "--bundle-only"], cwd=root, timeout=120
    )
    if rc != 0 or "GATE STATUS: PASS" not in out:
        tail = (out + "\n" + err).strip().splitlines()[-10:]
        return CheckResult(
            check_id=check_id,
            tier=1,
            status="FAIL",
            summary=f"Sealed bundle gate failed (exit={rc})",
            details=tail,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=1,
        status="PASS",
        summary="thesis_handoff_bundle/scripts/verify_benchmark_gate.py --bundle-only passed (EXIT 0, GATE STATUS: PASS)",
        elapsed_sec=elapsed,
    )


def check_t1_3_audit_deliverables(root: Path, strict: bool = False) -> CheckResult:
    """T1.3: Verify deliverables_unified/audit/ completeness, D1-D7 ledger, and >=10 BibTeX entries."""
    t0 = time.monotonic()
    check_id = "T1.3_audit_deliverables"
    req_files = [
        "deliverables_unified/audit/WORKSPACE_TRACEABILITY_INVENTORY.md",
        "deliverables_unified/audit/DISCREPANCY_LEDGER.md",
        "deliverables_unified/audit/REFRAMING_AND_UNIFIED_SPEC.md",
        "deliverables_unified/audit/references_verified.bib",
    ]
    ok, missing = require_paths(root, req_files)
    if not ok:
        return make_missing_result(check_id, 1, missing, elapsed_sec=time.monotonic() - t0)

    issues: list[str] = []
    ledger_text = (root / "deliverables_unified/audit/DISCREPANCY_LEDGER.md").read_text(
        encoding="utf-8", errors="replace"
    )
    missing_d = [f"D{i}" for i in range(1, 8) if not re.search(rf"\bD{i}\b", ledger_text)]
    if missing_d:
        issues.append(f"DISCREPANCY_LEDGER.md missing discrepancy IDs: {', '.join(missing_d)}")

    bib_text = (root / "deliverables_unified/audit/references_verified.bib").read_text(
        encoding="utf-8", errors="replace"
    )
    entries = parse_bibtex_entries(bib_text)
    if len(entries) < 10:
        issues.append(f"references_verified.bib has only {len(entries)} entries (expected >= 10)")

    dated_types = {
        "article",
        "inproceedings",
        "proceedings",
        "book",
        "incollection",
        "phdthesis",
        "mastersthesis",
        "techreport",
    }
    misc_types = {"misc", "online", "dataset"}
    bad_entries: list[str] = []
    for entry in entries:
        key = entry.get("_key", "<unknown>")
        etype = entry.get("_type", "").lower()
        if etype in dated_types:
            missing_fields = [f for f in ("author", "title", "year") if not entry.get(f, "").strip()]
        elif etype in misc_types:
            missing_fields = [f for f in ("author", "title") if not entry.get(f, "").strip()]
            has_locator = any(entry.get(f, "").strip() for f in ("year", "url", "doi", "howpublished"))
            if not has_locator:
                missing_fields.append("year|url|doi|howpublished")
        else:
            missing_fields = [f for f in ("author", "title") if not entry.get(f, "").strip()]
            if not any(entry.get(f, "").strip() for f in ("year", "url", "doi")):
                missing_fields.append("year|url|doi")
        if missing_fields:
            bad_entries.append(f"{key} (missing {', '.join(missing_fields)})")
    if bad_entries:
        issues.append(f"Incomplete BibTeX entries: {', '.join(bad_entries[:5])}")

    elapsed = time.monotonic() - t0
    if issues:
        return CheckResult(
            check_id=check_id,
            tier=1,
            status="FAIL",
            summary="Audit deliverables validation failed",
            details=issues,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=1,
        status="PASS",
        summary=f"Audit deliverables verified (D1-D7 present, {len(entries)} valid BibTeX entries)",
        elapsed_sec=elapsed,
    )


def _find_manifest_with_sha256(stage_dir: Path, root_outputs: Path, stage_name: str) -> tuple[Path | None, str | None]:
    candidates = [
        stage_dir / "checkpoints" / "manifest.json",
        stage_dir / "checkpoints" / f"{stage_name}_manifest.json",
        stage_dir / f"{stage_name}_manifest.json",
        stage_dir / "manifest.json",
        root_outputs / f"{stage_name}_manifest.json",
        root_outputs / "manifest.json",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file() and cand.stat().st_size > 0:
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                return cand, f"Invalid JSON in {cand}: {exc}"
            text = json.dumps(data)
            if "sha256" not in text.lower():
                return cand, f"Manifest {cand} lacks sha256 entries"
            return cand, None
    return None, None


_CKPT_EXTS = {".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".onnx", ".pkl", ".joblib", ".h5", ".keras"}
_METADATA_HASH_KEY_RE = re.compile(r"(?:^|_)(?:sha256|hash|digest|checksum)$", re.IGNORECASE)
_CKPT_SECTION_KEYS = {"checkpoints", "models"}


def _extract_manifest_entries(
    obj: object,
    parent_key: str = "",
    in_ckpt_section: bool = False,
) -> list[tuple[str, str]]:
    """Recursively extract (path_or_key, sha256) pairs from nested dict/list checkpoint manifests."""
    entries: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        sha_raw = obj.get("sha256") if "sha256" in obj else obj.get("SHA256")
        if isinstance(sha_raw, str):
            explicit_ref = (
                obj.get("path")
                or obj.get("file")
                or obj.get("filename")
                or obj.get("checkpoint")
                or obj.get("name")
            )
            if explicit_ref:
                entries.append((str(explicit_ref), sha_raw.strip().lower()))
            elif (
                parent_key
                and not _METADATA_HASH_KEY_RE.search(parent_key)
                and (in_ckpt_section or Path(parent_key).suffix.lower() in _CKPT_EXTS)
            ):
                entries.append((str(parent_key), sha_raw.strip().lower()))
        for k, v in obj.items():
            k_str = str(k)
            if _METADATA_HASH_KEY_RE.search(k_str):
                continue
            child_in_section = in_ckpt_section or (k_str.lower() in _CKPT_SECTION_KEYS)
            if isinstance(v, str) and re.fullmatch(r"[0-9a-fA-F]{64}", v.strip()):
                if in_ckpt_section or Path(k_str).suffix.lower() in _CKPT_EXTS:
                    entries.append((k_str, v.strip().lower()))
            elif isinstance(v, (dict, list)):
                entries.extend(
                    _extract_manifest_entries(v, parent_key=k_str, in_ckpt_section=child_in_section)
                )
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                entries.extend(
                    _extract_manifest_entries(item, parent_key=parent_key, in_ckpt_section=in_ckpt_section)
                )
    return entries


def _verify_strict_checkpoints(root: Path, m_path: Path, stage_dir: Path, stage_name: str) -> list[str]:
    issues: list[str] = []
    default_ckpt_dir = stage_dir / "checkpoints"
    if default_ckpt_dir.exists() and default_ckpt_dir.is_dir():
        ckpt_dir = default_ckpt_dir
        using_dedicated_dir = True
    else:
        ckpt_dir = m_path.parent
        using_dedicated_dir = False

    if not ckpt_dir.exists() or not ckpt_dir.is_dir():
        return [f"{stage_name}: --strict requires checkpoints directory '{default_ckpt_dir.relative_to(root).as_posix()}'"]

    ckpt_files = [
        p
        for p in ckpt_dir.rglob("*")
        if p.is_file()
        and p.name != "manifest.json"
        and not p.name.endswith("_manifest.json")
        and p.stat().st_size > 0
        and (
            (using_dedicated_dir and p.suffix.lower() not in {".json", ".parquet", ".csv", ".tsv"})
            or (not using_dedicated_dir and p.suffix.lower() in _CKPT_EXTS)
        )
    ]
    min_ckpts = 2 if stage_name == "stage1" else 1
    if len(ckpt_files) < min_ckpts:
        issues.append(
            f"{stage_name}: --strict requires >= {min_ckpts} non-empty checkpoint file(s) in {ckpt_dir.relative_to(root).as_posix()} (found {len(ckpt_files)})"
        )

    try:
        data = json.loads(m_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{stage_name}: failed to parse manifest '{m_path.name}': {exc}"]

    entries = _extract_manifest_entries(data)
    if not entries:
        issues.append(f"{stage_name}: manifest '{m_path.name}' yielded 0 checkpoint SHA-256 entries (--strict)")
        return issues

    verified_paths: set[Path] = set()
    for ref, exp_sha in entries:
        if not re.fullmatch(r"[0-9a-f]{64}", exp_sha):
            issues.append(f"{stage_name}: invalid sha256 digest '{exp_sha}' for '{ref}'")
            continue
        cands = [
            m_path.parent / ref,
            ckpt_dir / ref,
            stage_dir / ref,
            root / ref,
        ]
        # Also allow key without extension (e.g. 'nograph_seed42' -> 'nograph_seed42.pt')
        if "." not in Path(ref).name:
            cands.extend(p for p in ckpt_files if p.stem == ref)
        found = next((p for p in cands if p.exists() and p.is_file()), None)
        if found is None:
            issues.append(f"{stage_name}: manifest checkpoint '{ref}' missing on disk (--strict)")
        else:
            actual_sha = hashlib.sha256(found.read_bytes()).hexdigest().lower()
            if actual_sha != exp_sha:
                issues.append(
                    f"{stage_name}: SHA-256 mismatch for '{found.name}' (manifest={exp_sha[:12]}..., disk={actual_sha[:12]}...)"
                )
            else:
                verified_paths.add(found.resolve())

    if len(verified_paths) < min_ckpts:
        issues.append(
            f"{stage_name}: --strict requires >= {min_ckpts} distinct verified checkpoint file(s) (verified {len(verified_paths)})"
        )

    disk_ckpt_resolved = {p.resolve(): p for p in ckpt_files if p.suffix.lower() in _CKPT_EXTS}
    unmanifested = sorted(
        p.relative_to(root).as_posix()
        for rp, p in disk_ckpt_resolved.items()
        if rp not in verified_paths
    )
    if unmanifested:
        issues.append(
            f"{stage_name}: unmanifested or unverified on-disk checkpoint file(s) in {ckpt_dir.relative_to(root).as_posix()}: {', '.join(unmanifested[:5])}"
        )
    return issues


def check_t1_4_unified_cleanroom_structure(root: Path, strict: bool = False) -> CheckResult:
    """T1.4: Verify unified_cleanroom/ package layout, Stage 1/2 outputs, and checkpoint SHA-256 manifests."""
    t0 = time.monotonic()
    check_id = "T1.4_unified_cleanroom_structure"
    req_paths = [
        "unified_cleanroom/__init__.py",
        "unified_cleanroom/verify_unified_pipeline.py",
        "unified_cleanroom/data",
        "unified_cleanroom/models",
        "unified_cleanroom/train",
        "unified_cleanroom/eval",
        "unified_cleanroom/outputs/stage1/stage1_metrics.json",
        "unified_cleanroom/outputs/stage1/stage1_bootstrap.json",
        "unified_cleanroom/outputs/stage1/stage1_predictions.parquet",
        "unified_cleanroom/outputs/stage1/stage1_error_analysis.json",
        "unified_cleanroom/outputs/stage2/stage2_metrics.json",
        "unified_cleanroom/outputs/stage2/stage2_utr_disjoint.json",
        "unified_cleanroom/outputs/stage2/stage2_predictions.parquet",
    ]
    ok, missing = require_paths(root, req_paths)
    if not ok:
        return make_missing_result(check_id, 1, missing, elapsed_sec=time.monotonic() - t0)

    issues: list[str] = []
    s2_per_mirna_json = root / "unified_cleanroom/outputs/stage2/stage2_per_mirna.json"
    s2_per_mirna_csv = root / "unified_cleanroom/outputs/stage2/stage2_per_mirna.csv"
    if not (
        (s2_per_mirna_json.exists() and s2_per_mirna_json.stat().st_size > 0)
        or (s2_per_mirna_csv.exists() and s2_per_mirna_csv.stat().st_size > 0)
    ):
        return make_missing_result(
            check_id,
            1,
            ["unified_cleanroom/outputs/stage2/stage2_per_mirna.{json,csv}"],
            elapsed_sec=time.monotonic() - t0,
        )

    outputs_dir = root / "unified_cleanroom/outputs"
    for stage_name in ("stage1", "stage2"):
        stage_dir = outputs_dir / stage_name
        m_path, m_err = _find_manifest_with_sha256(stage_dir, outputs_dir, stage_name)
        if m_path is None:
            issues.append(f"Missing {stage_name} checkpoint SHA-256 manifest JSON")
        elif m_err:
            issues.append(m_err)
        elif strict:
            issues.extend(_verify_strict_checkpoints(root, m_path, stage_dir, stage_name))

    elapsed = time.monotonic() - t0
    if issues:
        return CheckResult(
            check_id=check_id,
            tier=1,
            status="FAIL",
            summary="unified_cleanroom structure or checkpoint manifest incomplete",
            details=issues,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=1,
        status="PASS",
        summary="unified_cleanroom modules, Stage 1/2 outputs, and SHA-256 manifests verified",
        elapsed_sec=elapsed,
    )


def check_t1_5_blueprint_paper_thesis_structure(root: Path, strict: bool = False) -> CheckResult:
    """T1.5: Verify blueprint, provenance matrix CSV schema, figures, tables, paper, and thesis."""
    t0 = time.monotonic()
    check_id = "T1.5_blueprint_paper_thesis_structure"
    req_paths = [
        "deliverables_unified/blueprint/PAPER_BLUEPRINT.md",
        "deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv",
        "deliverables_unified/figures",
        "deliverables_unified/tables",
        "deliverables_unified/paper/main.tex",
        "deliverables_unified/paper/main.pdf",
        "deliverables_unified/thesis/main.tex",
        "deliverables_unified/thesis/main.pdf",
    ]
    ok, missing = require_paths(root, req_paths)
    if not ok:
        return make_missing_result(check_id, 1, missing, elapsed_sec=time.monotonic() - t0)

    issues: list[str] = []
    fig_pdfs = [p for p in (root / "deliverables_unified/figures").glob("*.pdf") if p.stat().st_size > 0]
    if not fig_pdfs:
        issues.append("deliverables_unified/figures/ contains no non-empty *.pdf figures")

    tbl_texs = [p for p in (root / "deliverables_unified/tables").glob("*.tex") if p.stat().st_size > 0]
    if not tbl_texs:
        issues.append("deliverables_unified/tables/ contains no non-empty *.tex tables")

    prov_path = root / "deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv"
    req_cols = {
        "claim_id",
        "deliverable",
        "location",
        "metric_name",
        "reported_value",
        "precision_dp",
        "source_artifact",
        "source_key",
    }
    try:
        with prov_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            headers = set(reader.fieldnames or [])
            rows = list(reader)
        missing_cols = sorted(req_cols - headers)
        if missing_cols:
            issues.append(f"EVIDENCE_PROVENANCE_MATRIX.csv missing required columns: {', '.join(missing_cols)}")
        if not rows:
            issues.append("EVIDENCE_PROVENANCE_MATRIX.csv has 0 data rows")
    except Exception as exc:
        issues.append(f"Failed to read EVIDENCE_PROVENANCE_MATRIX.csv: {exc}")

    elapsed = time.monotonic() - t0
    if issues:
        return CheckResult(
            check_id=check_id,
            tier=1,
            status="FAIL",
            summary="Blueprint/Paper/Thesis structural validation failed",
            details=issues,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=1,
        status="PASS",
        summary=(
            f"Blueprint, provenance matrix ({len(rows)} rows), {len(fig_pdfs)} figures, "
            f"{len(tbl_texs)} tables, paper PDF, and thesis PDF verified"
        ),
        elapsed_sec=elapsed,
    )


def run_tier1(root: Path, strict: bool = False) -> list[CheckResult]:
    return [
        check_t1_1_sealed_cleanroom_gate(root, strict=strict),
        check_t1_2_sealed_bundle_gate(root, strict=strict),
        check_t1_3_audit_deliverables(root, strict=strict),
        check_t1_4_unified_cleanroom_structure(root, strict=strict),
        check_t1_5_blueprint_paper_thesis_structure(root, strict=strict),
    ]
