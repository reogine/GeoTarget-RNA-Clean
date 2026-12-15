"""Self-tests for Tier 1 gate & structural completeness checks."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests_e2e_unified.tier1_gates_and_structure import (
    check_t1_1_sealed_cleanroom_gate,
    check_t1_2_sealed_bundle_gate,
    check_t1_3_audit_deliverables,
    check_t1_4_unified_cleanroom_structure,
    check_t1_5_blueprint_paper_thesis_structure,
)
from tests_e2e_unified.tests_self.fixture_builder import create_clean_synthetic_workspace


class TestTier1Structure(unittest.TestCase):
    def test_clean_fixture_passes_all_tier1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            for fn in (
                check_t1_1_sealed_cleanroom_gate,
                check_t1_2_sealed_bundle_gate,
                check_t1_3_audit_deliverables,
                check_t1_4_unified_cleanroom_structure,
                check_t1_5_blueprint_paper_thesis_structure,
            ):
                res = fn(root)
                self.assertEqual(res.status, "PASS", msg=f"{res.check_id}: {res.summary} {res.details}")

    def test_t1_1_catches_failing_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            (root / "cleanroom_thesis_pipeline/verify_cleanroom.py").write_text(
                "import sys\nprint('FAIL')\nsys.exit(1)\n", encoding="utf-8"
            )
            res = check_t1_1_sealed_cleanroom_gate(root)
            self.assertEqual(res.status, "FAIL")

    def test_t1_3_catches_missing_d7_and_short_bib(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            (root / "deliverables_unified/audit/DISCREPANCY_LEDGER.md").write_text("D1 D2 D3\n", encoding="utf-8")
            (root / "deliverables_unified/audit/references_verified.bib").write_text(
                "@article{only1,\n author={A},\n title={T},\n year={2024}\n}\n", encoding="utf-8"
            )
            res = check_t1_3_audit_deliverables(root)
            self.assertEqual(res.status, "FAIL")
            joined = "\n".join(res.details)
            self.assertIn("D7", joined)
            self.assertIn("10", joined)

    def test_t1_3_allows_misc_without_year_and_catches_invalid_misc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            res_ok = check_t1_3_audit_deliverables(root)
            self.assertEqual(res_ok.status, "PASS", msg=res_ok.details)

            bib_path = root / "deliverables_unified/audit/references_verified.bib"
            bib_text = bib_path.read_text(encoding="utf-8")
            bib_path.write_text(
                bib_text + "\n@misc{bad_misc,\n  author={X},\n  title={No Locator}\n}\n",
                encoding="utf-8",
            )
            res_bad = check_t1_3_audit_deliverables(root)
            self.assertEqual(res_bad.status, "FAIL")
            self.assertIn("bad_misc", "\n".join(res_bad.details))

    def test_t1_4_catches_missing_manifest_and_strict_sha_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            self.assertEqual(check_t1_4_unified_cleanroom_structure(root, strict=True).status, "PASS")

            # Corrupt checkpoint bytes -> --strict must catch SHA-256 mismatch
            (root / "unified_cleanroom/outputs/stage1/checkpoints/nograph_seed42.pt").write_bytes(b"corrupted")
            res_sha = check_t1_4_unified_cleanroom_structure(root, strict=True)
            self.assertEqual(res_sha.status, "FAIL")
            self.assertIn("SHA-256 mismatch", "\n".join(res_sha.details))

            (root / "unified_cleanroom/outputs/stage1/checkpoints/manifest.json").unlink()
            res = check_t1_4_unified_cleanroom_structure(root)
            self.assertEqual(res.status, "FAIL")
            self.assertIn("sha-256 manifest", res.details[0].lower())

    def test_t1_4_strict_nested_manifest_sha_and_alt_stage_dir_location(self) -> None:
        import hashlib
        import json
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            s1_dir = root / "unified_cleanroom/outputs/stage1"
            ckpt_dir = s1_dir / "checkpoints"

            # Move checkpoints directly under stage1/ and use nested manifest stage1_manifest.json
            for pt in ckpt_dir.glob("*.pt"):
                shutil.move(str(pt), str(s1_dir / pt.name))
            shutil.rmtree(ckpt_dir)

            nested_manifest = {
                "models": {
                    "NoGraph": {
                        "seed42": {
                            "path": "nograph_seed42.pt",
                            "sha256": hashlib.sha256(b"ckpt1_42").hexdigest(),
                        },
                        "seed43": {
                            "path": "nograph_seed43.pt",
                            "sha256": hashlib.sha256(b"ckpt1_43").hexdigest(),
                        },
                    }
                }
            }
            m_path = s1_dir / "stage1_manifest.json"
            m_path.write_text(json.dumps(nested_manifest), encoding="utf-8")

            res_ok = check_t1_4_unified_cleanroom_structure(root, strict=True)
            self.assertEqual(res_ok.status, "PASS", msg=res_ok.details)

            # Bogus SHA-256 inside nested manifest must FAIL under --strict
            nested_manifest["models"]["NoGraph"]["seed42"]["sha256"] = "0" * 64
            m_path.write_text(json.dumps(nested_manifest), encoding="utf-8")
            res_bad = check_t1_4_unified_cleanroom_structure(root, strict=True)
            self.assertEqual(res_bad.status, "FAIL")
            self.assertIn("SHA-256 mismatch", "\n".join(res_bad.details))

    def test_t1_4_strict_allows_metadata_sha256_and_catches_duplicate_manifest_entry(self) -> None:
        import hashlib
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            m_path = root / "unified_cleanroom/outputs/stage1/checkpoints/manifest.json"
            m_data = json.loads(m_path.read_text(encoding="utf-8"))
            m_data["config_sha256"] = "a" * 64
            m_data["checkpoints"]["dataset_checksum"] = "b" * 64
            m_path.write_text(json.dumps(m_data), encoding="utf-8")

            res_ok = check_t1_4_unified_cleanroom_structure(root, strict=True)
            self.assertEqual(res_ok.status, "PASS", msg=res_ok.details)

            # Duplicating a single valid checkpoint while second checkpoint on disk is tampered must FAIL
            h42 = hashlib.sha256(b"ckpt1_42").hexdigest()
            (root / "unified_cleanroom/outputs/stage1/checkpoints/nograph_seed43.pt").write_bytes(b"TAMPERED")
            dup_manifest = [
                {"path": "nograph_seed42.pt", "sha256": h42},
                {"path": "nograph_seed42.pt", "sha256": h42},
            ]
            m_path.write_text(json.dumps(dup_manifest), encoding="utf-8")
            res_dup = check_t1_4_unified_cleanroom_structure(root, strict=True)
            self.assertEqual(res_dup.status, "FAIL")
            joined = "\n".join(res_dup.details)
            self.assertIn("distinct verified checkpoint", joined)
            self.assertIn("unmanifested", joined)

    def test_t1_5_catches_missing_provenance_col_and_missing_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            (root / "deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv").write_text(
                "claim_id,reported_value\nC1,0.5\n", encoding="utf-8"
            )
            res = check_t1_5_blueprint_paper_thesis_structure(root)
            self.assertEqual(res.status, "FAIL")
            self.assertIn("source_artifact", "\n".join(res.details))


if __name__ == "__main__":
    unittest.main()
