"""Unified Cleanroom Pipeline Gate (T4.1): SHA-256 manifests, leakage audits, and metric recomputation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests_e2e_unified.tier1_gates_and_structure import (
    _find_manifest_with_sha256,
    _verify_strict_checkpoints,
)
from tests_e2e_unified.tier2_forensics_and_metrics import (
    _audit_stage1_leakage,
    _audit_stage2_leakage,
    _recompute_stage1,
    _recompute_stage2,
    check_t2_1_ast_anti_hardcoding,
)


def verify_stage(root: Path, stage_name: str, tol: float = 1e-5) -> list[str]:
    issues: list[str] = []
    outputs_dir = root / "unified_cleanroom" / "outputs"
    stage_dir = outputs_dir / stage_name
    m_path, m_err = _find_manifest_with_sha256(stage_dir, outputs_dir, stage_name)
    if m_path is None:
        issues.append(f"{stage_name}: missing SHA-256 checkpoint manifest")
    elif m_err:
        issues.append(f"{stage_name}: {m_err}")
    else:
        issues.extend(_verify_strict_checkpoints(root, m_path, stage_dir, stage_name))

    if stage_name == "stage1":
        ok, missing, leak_issues = _audit_stage1_leakage(root)
        if not ok or missing:
            issues.append(f"stage1 leakage missing: {missing}")
        issues.extend(leak_issues)
        met_missing, met_issues, n_pairs = _recompute_stage1(root, tol=tol)
        if met_missing:
            issues.append(f"stage1 metrics missing: {met_missing}")
        issues.extend(met_issues)
        if n_pairs == 0:
            issues.append("stage1 verified 0 (cohort, model) pairs")
    elif stage_name == "stage2":
        ok, missing, leak_issues = _audit_stage2_leakage(root)
        if not ok or missing:
            issues.append(f"stage2 leakage missing: {missing}")
        issues.extend(leak_issues)
        met_missing, met_issues, n_pairs = _recompute_stage2(root, tol=tol)
        if met_missing:
            issues.append(f"stage2 metrics missing: {met_missing}")
        issues.extend(met_issues)
        if n_pairs == 0:
            issues.append("stage2 verified 0 (cohort, model) pairs")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify unified_cleanroom pipeline integrity.")
    parser.add_argument("--stage", choices=["1", "2", "all", "auto"], default="auto")
    parser.add_argument("--tol", type=float, default=1e-5)
    args = parser.parse_args()

    t21 = check_t2_1_ast_anti_hardcoding(PROJECT_ROOT)
    print(f"[T2.1 AST Forensics] {t21.status}: {t21.summary}")
    if t21.status != "PASS":
        print(json.dumps(t21.details, indent=2))
        return 1

    stages: list[str] = []
    if args.stage == "1":
        stages = ["stage1"]
    elif args.stage == "2":
        stages = ["stage2"]
    elif args.stage == "all":
        stages = ["stage1", "stage2"]
    else:
        stages = ["stage1"]
        if (PROJECT_ROOT / "unified_cleanroom" / "outputs" / "stage2" / "stage2_metrics.json").exists():
            stages.append("stage2")

    all_issues: list[str] = []
    for st in stages:
        st_issues = verify_stage(PROJECT_ROOT, st, tol=args.tol)
        if st_issues:
            all_issues.extend(st_issues)
            print(f"[{st.upper()}] FAIL: {st_issues}")
        else:
            print(f"[{st.upper()}] PASS")

    if all_issues:
        return 1
    print("GATE STATUS: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
