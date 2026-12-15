"""Self-tests for Tier 2 split-leakage audit (T2.2)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from tests_e2e_unified.tier2_forensics_and_metrics import check_t2_2_split_leakage_audit
from tests_e2e_unified.tests_self.fixture_builder import create_clean_synthetic_workspace


class TestTier2SplitLeakage(unittest.TestCase):
    def test_clean_disjoint_splits_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            res = check_t2_2_split_leakage_audit(root)
            self.assertEqual(res.status, "PASS", msg=res.details)

    def test_catches_stage1_index_mirna_and_flag_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            man_path = root / "unified_cleanroom/outputs/stage1/stage1_split_manifest.json"
            data = json.loads(man_path.read_text(encoding="utf-8"))
            data["val_indices"].append(0)
            data["train_mirnas"].append("taaagtgc")
            data["val_disjoint_gene_clusters"].append("GC_1")
            data["val_disjoint_seeds"].append("CUACUGA")
            man_path.write_text(json.dumps(data), encoding="utf-8")

            p1 = root / "unified_cleanroom/outputs/stage1/stage1_predictions.parquet"
            df1 = pd.read_parquet(p1)
            df1.loc[10, "is_target_disjoint_from_train"] = True
            df1.to_parquet(p1, index=False)

            res = check_t2_2_split_leakage_audit(root)
            self.assertEqual(res.status, "FAIL")
            joined = "\n".join(res.details)
            self.assertIn("index overlap", joined)
            self.assertIn("Manakov miRNA leakage", joined)
            self.assertIn("gene_cluster_ID overlap", joined)
            self.assertIn("seed overlap", joined)
            self.assertIn("is_target_disjoint_from_train", joined)

    def test_catches_stage2_internal_and_utr_disjoint_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            man_path = root / "unified_cleanroom/outputs/stage2/stage2_split_manifest.json"
            data = json.loads(man_path.read_text(encoding="utf-8"))
            data["agarwal_val_refseqs"].append("NM_0001")
            data["agarwal_val_utrs"].append("AUGCGG1UUUU")
            data["agarwal_train_refseqs"].append("NM_1000")
            data["agarwal_train_mirnas"].append("CAAAGTGCAA")
            man_path.write_text(json.dumps(data), encoding="utf-8")

            res = check_t2_2_split_leakage_audit(root)
            self.assertEqual(res.status, "FAIL")
            joined = "\n".join(res.details)
            self.assertIn("RefSeq leakage", joined)
            self.assertIn("3'UTR leakage", joined)
            self.assertIn("7mer-m8 seed leakage", joined)
            self.assertIn("UTR-disjoint subset leaks", joined)

    def test_mirbase_ids_distinct_pass_while_prefix_arm_refseq_version_whitespace_and_val_leak_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            man2 = root / "unified_cleanroom/outputs/stage2/stage2_split_manifest.json"
            d2 = json.loads(man2.read_text(encoding="utf-8"))
            d2["agarwal_train_mirnas"] = ["hsa-miR-21-5p", "hsa-let-7a-5p"]
            d2["agarwal_val_mirnas"] = ["hsa-miR-145-5p"]
            man2.write_text(json.dumps(d2), encoding="utf-8")

            p2 = root / "unified_cleanroom/outputs/stage2/stage2_predictions.parquet"
            df2 = pd.read_parquet(p2)
            df2["miRNA"] = ["hsa-miR-155-5p"] * 4 + ["hsa-miR-122-5p"] * 4
            df2.to_parquet(p2, index=False)

            res_ok = check_t2_2_split_leakage_audit(root)
            self.assertEqual(res_ok.status, "PASS", msg=res_ok.details)

            # Now inject: miR-21 (matches hsa-miR-21-5p), NM_001234.1 vs NM_001234.2, internal UTR whitespace,
            # va_mir overlapping test, and non-zero stage2_utr_disjoint.json overlap
            d2["agarwal_train_refseqs"].append("NM_001234.1")
            d2["agarwal_val_refseqs"].append("NM_001234.2")
            d2["agarwal_val_mirnas"].append("hsa-miR-122-5p")
            man2.write_text(json.dumps(d2), encoding="utf-8")

            df2.loc[0, "miRNA"] = "miR-21"
            df2.loc[0, "UTR_sequence"] = "atgc gg1tttt\n"
            df2.to_parquet(p2, index=False)

            utr_j = root / "unified_cleanroom/outputs/stage2/stage2_utr_disjoint.json"
            uj = json.loads(utr_j.read_text(encoding="utf-8"))
            uj["refseq_overlap"] = 2
            utr_j.write_text(json.dumps(uj), encoding="utf-8")

            res_bad = check_t2_2_split_leakage_audit(root)
            self.assertEqual(res_bad.status, "FAIL")
            joined = "\n".join(res_bad.details)
            self.assertIn("train vs McGeary test miRNA leakage", joined)
            self.assertIn("val vs McGeary test miRNA leakage", joined)
            self.assertIn("RefSeq leakage", joined)
            self.assertIn("UTR-disjoint subset leaks", joined)
            self.assertIn("refseq_overlap=2", joined)

    def test_malformed_and_missing_external_manifest_returns_structured_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            (root / "unified_cleanroom/outputs/stage1/stage1_split_manifest.json").write_text(
                "{not-valid-json", encoding="utf-8"
            )
            man2 = root / "unified_cleanroom/outputs/stage2/stage2_split_manifest.json"
            d2 = json.loads(man2.read_text(encoding="utf-8"))
            d2.pop("agarwal_train_mirnas")
            d2["agarwal_train_mirnas_path"] = "unified_cleanroom/outputs/stage2/nonexistent_mirnas.json"
            man2.write_text(json.dumps(d2), encoding="utf-8")

            res = check_t2_2_split_leakage_audit(root)
            self.assertEqual(res.status, "FAIL")
            joined = "\n".join(res.details)
            self.assertIn("invalid JSON", joined)
            self.assertIn("nonexistent_mirnas.json", joined)

    def test_catches_mirbase_star_and_dotted_subvariant_leakage_while_keeping_7a_7b_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            man2 = root / "unified_cleanroom/outputs/stage2/stage2_split_manifest.json"
            d2 = json.loads(man2.read_text(encoding="utf-8"))
            d2["agarwal_train_mirnas"] = ["hsa-let-7a*", "hsa-miR-21*"]
            d2["agarwal_val_mirnas"] = ["hsa-miR-145-5p"]
            man2.write_text(json.dumps(d2), encoding="utf-8")

            p2 = root / "unified_cleanroom/outputs/stage2/stage2_predictions.parquet"
            df2 = pd.read_parquet(p2)
            df2["miRNA"] = ["hsa-let-7b"] * 4 + ["hsa-miR-210"] * 4
            df2.to_parquet(p2, index=False)

            res_ok = check_t2_2_split_leakage_audit(root)
            self.assertEqual(res_ok.status, "PASS", msg=res_ok.details)

            # Now inject star + dotted sub-variant overlap: hsa-let-7a* vs let-7a, hsa-miR-124-3p.1 vs hsa-miR-124-3p
            d2["agarwal_train_mirnas"] = ["hsa-let-7a*", "hsa-miR-124-3p.1"]
            man2.write_text(json.dumps(d2), encoding="utf-8")
            df2["miRNA"] = ["let-7a"] * 4 + ["hsa-miR-124-3p"] * 4
            df2.to_parquet(p2, index=False)

            res_bad = check_t2_2_split_leakage_audit(root)
            self.assertEqual(res_bad.status, "FAIL")
            self.assertIn("train vs McGeary test miRNA leakage: 2", "\n".join(res_bad.details))

    def test_catches_mirbase_star_before_arm_5p_3p_leakage(self) -> None:
        from tests_e2e_unified.common import canonicalize_mirna_id

        self.assertEqual(canonicalize_mirna_id("hsa-miR-21*-5p"), "mir-21")
        self.assertEqual(canonicalize_mirna_id("hsa-miR-21*-3p.1"), "mir-21")
        self.assertEqual(canonicalize_mirna_id("hsa-miR-210*-5p"), "mir-210")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            man2 = root / "unified_cleanroom/outputs/stage2/stage2_split_manifest.json"
            d2 = json.loads(man2.read_text(encoding="utf-8"))
            d2["agarwal_train_mirnas"] = ["hsa-miR-21*-5p"]
            d2["agarwal_val_mirnas"] = ["hsa-miR-145-5p"]
            man2.write_text(json.dumps(d2), encoding="utf-8")

            p2 = root / "unified_cleanroom/outputs/stage2/stage2_predictions.parquet"
            df2 = pd.read_parquet(p2)
            df2["miRNA"] = ["hsa-miR-210-5p"] * 8
            df2.to_parquet(p2, index=False)
            self.assertEqual(check_t2_2_split_leakage_audit(root).status, "PASS")

            df2["miRNA"] = ["hsa-miR-21-5p"] * 8
            df2.to_parquet(p2, index=False)
            res_bad = check_t2_2_split_leakage_audit(root)
            self.assertEqual(res_bad.status, "FAIL")
            self.assertIn("train vs McGeary test miRNA leakage: 1", "\n".join(res_bad.details))


if __name__ == "__main__":
    unittest.main()
