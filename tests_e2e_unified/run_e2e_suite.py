"""Single CLI entry point for the 4-tier E2E Verification Suite (tests_e2e_unified)."""
from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

# Ensure workspace root is importable when invoked as `python3 tests_e2e_unified/run_e2e_suite.py`
SUITE_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = SUITE_DIR.parent
if str(DEFAULT_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_ROOT))

from tests_e2e_unified.common import CheckResult, format_json_report, format_text_report
from tests_e2e_unified.tier1_gates_and_structure import run_tier1
from tests_e2e_unified.tier2_forensics_and_metrics import run_tier2
from tests_e2e_unified.tier3_docs_and_consistency import run_tier3
from tests_e2e_unified.tier4_e2e_and_review import run_tier4


def parse_tiers(tier_arg: str) -> list[int]:
    val = tier_arg.strip().lower()
    if val == "all":
        return [1, 2, 3, 4]
    tiers: list[int] = []
    for tok in val.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok not in {"1", "2", "3", "4"}:
            raise ValueError(f"Invalid tier '{tok}' (expected 1, 2, 3, 4, or all)")
        t_int = int(tok)
        if t_int not in tiers:
            tiers.append(t_int)
    if not tiers:
        raise ValueError("No valid tiers selected")
    return sorted(tiers)


def run_self_tests(verbosity: int = 2) -> int:
    self_dir = SUITE_DIR / "tests_self"
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(self_dir), pattern="test_*.py", top_level_dir=str(DEFAULT_ROOT))
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opaque-box 4-tier E2E Verification Suite for mRNAmiRNApa."
    )
    parser.add_argument(
        "--tier",
        default="all",
        help="Comma-separated tier numbers from {1,2,3,4} or 'all' (default: all).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Strict verification mode.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run standalone unit self-tests under tests_e2e_unified/tests_self/.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Workspace root directory to verify (defaults to repository root).",
    )
    parser.add_argument(
        "--recompile",
        action="store_true",
        help="Recompile paper & thesis LaTeX sources in a temporary directory during Tier 3.",
    )

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_tests()

    try:
        selected_tiers = parse_tiers(args.tier)
    except ValueError as exc:
        print(f"Argument error: {exc}", file=sys.stderr)
        return 2

    root = args.root.resolve()
    results: list[CheckResult] = []
    if 1 in selected_tiers:
        results.extend(run_tier1(root, strict=args.strict))
    if 2 in selected_tiers:
        results.extend(run_tier2(root, strict=args.strict))
    if 3 in selected_tiers:
        results.extend(run_tier3(root, strict=args.strict, recompile=args.recompile))
    if 4 in selected_tiers:
        results.extend(run_tier4(root, strict=args.strict))

    if args.json:
        print(format_json_report(results, root=root, strict=args.strict))
    else:
        print(format_text_report(results, root=root, strict=args.strict))

    all_pass = all(r.status == "PASS" for r in results)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
