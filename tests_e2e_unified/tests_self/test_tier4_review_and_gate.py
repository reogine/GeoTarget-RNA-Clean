"""Self-tests for Tier 4 unified gate & peer-review readiness audit."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from tests_e2e_unified.tier4_e2e_and_review import (
    check_t4_1_unified_pipeline_e2e_gate,
    check_t4_2_peer_review_readiness_audit,
)
from tests_e2e_unified.tests_self.fixture_builder import create_clean_synthetic_workspace


class TestTier4ReviewAndGate(unittest.TestCase):
    def test_clean_workspace_passes_tier4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            r1 = check_t4_1_unified_pipeline_e2e_gate(root)
            r2 = check_t4_2_peer_review_readiness_audit(root)
            self.assertEqual(r1.status, "PASS", msg=r1.details)
            self.assertEqual(r2.status, "PASS", msg=r2.details)

    def test_t4_1_catches_failing_unified_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            (root / "unified_cleanroom/verify_unified_pipeline.py").write_text(
                "import sys\nsys.exit(1)\n", encoding="utf-8"
            )
            r1 = check_t4_1_unified_pipeline_e2e_gate(root)
            self.assertEqual(r1.status, "FAIL")

    def test_t4_2_catches_secondary_narrative_in_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            prov_path = root / "deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv"
            with prov_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            rows[0]["source_artifact"] = "COAUTHOR_REVIEW_SUMMARY.md"
            with prov_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            r2 = check_t4_2_peer_review_readiness_audit(root)
            self.assertEqual(r2.status, "FAIL")
            self.assertIn("COAUTHOR_REVIEW_SUMMARY.md", "\n".join(r2.details))

    def test_t4_2_catches_missing_tost_holm_error_analysis_and_stage2_baselines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            boot_p = root / "unified_cleanroom/outputs/stage1/stage1_bootstrap.json"
            boot_p.write_text(json.dumps({"ci": [0.8, 0.9]}), encoding="utf-8")

            err_p = root / "unified_cleanroom/outputs/stage1/stage1_error_analysis.json"
            err_p.write_text(json.dumps({"other": 1}), encoding="utf-8")

            s2_p = root / "unified_cleanroom/outputs/stage2/stage2_metrics.json"
            s2_data = json.loads(s2_p.read_text(encoding="utf-8"))
            for cname in list(s2_data["cohorts"].keys()):
                s2_data["cohorts"][cname].pop("miRBind2_3UTR", None)
                s2_data["cohorts"][cname].pop("CanonicalSeed", None)
            s2_p.write_text(json.dumps(s2_data), encoding="utf-8")

            r2 = check_t4_2_peer_review_readiness_audit(root)
            self.assertEqual(r2.status, "FAIL")
            joined = "\n".join(r2.details)
            self.assertIn("tost", joined.lower())
            self.assertIn("seed-stratum", joined.lower())
            self.assertIn("klimentova", joined.lower())
            self.assertIn("mirbind", joined.lower())

    def test_t4_2_catches_stage2_baselines_only_in_note_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            s2_p = root / "unified_cleanroom/outputs/stage2/stage2_metrics.json"
            s2_data = json.loads(s2_p.read_text(encoding="utf-8"))
            for cname in list(s2_data["cohorts"].keys()):
                for b in ("TargetScan_8", "miRBind2_3UTR", "CanonicalSeed"):
                    s2_data["cohorts"][cname].pop(b, None)
            s2_data["note"] = "Excluded TargetScan, miRBind, and Canonical baselines"
            s2_p.write_text(json.dumps(s2_data), encoding="utf-8")

            r2 = check_t4_2_peer_review_readiness_audit(root)
            self.assertEqual(r2.status, "FAIL")
            joined = "\n".join(r2.details).lower()
            self.assertIn("targetscan", joined)
            self.assertIn("mirbind", joined)
            self.assertIn("canonical", joined)


if __name__ == "__main__":
    unittest.main()
