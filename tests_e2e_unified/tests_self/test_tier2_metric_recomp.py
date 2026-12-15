"""Self-tests for Tier 2 independent metric recomputation (T2.3)."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests_e2e_unified.tier2_forensics_and_metrics import check_t2_3_independent_metric_recomputation
from tests_e2e_unified.tests_self.fixture_builder import create_clean_synthetic_workspace


class TestTier2MetricRecomputation(unittest.TestCase):
    def test_exact_recomputation_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            res = check_t2_3_independent_metric_recomputation(root)
            self.assertEqual(res.status, "PASS", msg=res.details)

    def test_catches_1e4_metric_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            m1_path = root / "unified_cleanroom/outputs/stage1/stage1_metrics.json"
            m1 = json.loads(m1_path.read_text(encoding="utf-8"))
            m1["cohorts"]["AGO2_eCLIP_Manakov2022_leftout"]["NoGraph"]["aps"] -= 1e-4
            m1_path.write_text(json.dumps(m1), encoding="utf-8")

            m2_path = root / "unified_cleanroom/outputs/stage2/stage2_metrics.json"
            m2 = json.loads(m2_path.read_text(encoding="utf-8"))
            m2["cohorts"]["full"]["GeoTarget_3UTR"]["pearson_r"] += 1e-4
            m2_path.write_text(json.dumps(m2), encoding="utf-8")

            res = check_t2_3_independent_metric_recomputation(root)
            self.assertEqual(res.status, "FAIL")
            joined = "\n".join(res.details)
            self.assertIn("aps", joined)
            self.assertIn("pearson_r", joined)

    def test_catches_nan_and_out_of_bounds_prob(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            p1_path = root / "unified_cleanroom/outputs/stage1/stage1_predictions.parquet"
            df1 = pd.read_parquet(p1_path)
            df1.loc[0, "prob_NoGraph"] = 1.05
            df1.loc[1, "raw_prob_NoGraph"] = np.nan
            df1.to_parquet(p1_path, index=False)

            res = check_t2_3_independent_metric_recomputation(root)
            self.assertEqual(res.status, "FAIL")
            joined = "\n".join(res.details)
            self.assertIn("NaN", joined)
            self.assertIn("[0, 1]", joined)

    def test_catches_nan_json_single_class_stage1_and_constant_stage2_pred(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            # Single-class Stage 1 slice reporting finite AUROC + NaN JSON APS
            p1_path = root / "unified_cleanroom/outputs/stage1/stage1_predictions.parquet"
            df1 = pd.read_parquet(p1_path)
            df1.loc[df1["dataset"] == "AGO2_eCLIP_Klimentova2022_test", "label"] = 1
            df1.to_parquet(p1_path, index=False)

            m1_path = root / "unified_cleanroom/outputs/stage1/stage1_metrics.json"
            m1 = json.loads(m1_path.read_text(encoding="utf-8"))
            m1["cohorts"]["AGO2_eCLIP_Manakov2022_leftout"]["NoGraph"]["aps"] = float("nan")
            m1_path.write_text(json.dumps(m1), encoding="utf-8")

            # Constant Stage 2 predictions on one miRNA slice reporting finite pearson_r
            p2_path = root / "unified_cleanroom/outputs/stage2/stage2_predictions.parquet"
            df2 = pd.read_parquet(p2_path)
            df2.loc[df2["miRNA"] == "UAAAGUGCU", "GeoTarget_3UTR"] = 0.0
            df2.to_parquet(p2_path, index=False)

            res = check_t2_3_independent_metric_recomputation(root)
            self.assertEqual(res.status, "FAIL")
            joined = "\n".join(res.details)
            self.assertIn("non-finite metric", joined)
            self.assertIn("Stage 1 AGO2_eCLIP_Klimentova2022_test/NoGraph.auroc", joined)
            self.assertIn("Stage 2 per_mirna[UAAAGUGCU]/GeoTarget_3UTR.pearson_r", joined)

    def test_targetscan_nan_on_aligned_row_and_missing_mask_fail_while_csv_per_mirna_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            # Replace stage2_per_mirna.json with stage2_per_mirna.csv
            pm_json = root / "unified_cleanroom/outputs/stage2/stage2_per_mirna.json"
            pm_data = json.loads(pm_json.read_text(encoding="utf-8"))
            pm_json.unlink()
            pm_csv = root / "unified_cleanroom/outputs/stage2/stage2_per_mirna.csv"
            with pm_csv.open("w", encoding="utf-8", newline="") as f:
                fields = [
                    "miRNA",
                    "model",
                    "pearson_r",
                    "spearman_rho",
                    "r2",
                    "rmse",
                    "mae",
                    "binary_repression_auroc",
                    "binary_repression_ap",
                    "n_samples",
                ]
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for mir, mmap in pm_data.items():
                    for mod, mdict in mmap.items():
                        w.writerow({"miRNA": mir, "model": mod, **mdict})

            res_ok = check_t2_3_independent_metric_recomputation(root)
            self.assertEqual(res_ok.status, "PASS", msg=res_ok.details)

            # Inject NaN into TargetScan_8 on an is_ts_aligned==True row -> must FAIL
            p2_path = root / "unified_cleanroom/outputs/stage2/stage2_predictions.parquet"
            df2 = pd.read_parquet(p2_path)
            df2.loc[0, "TargetScan_8"] = np.nan
            df2.to_parquet(p2_path, index=False)

            res_bad_ts = check_t2_3_independent_metric_recomputation(root)
            self.assertEqual(res_bad_ts.status, "FAIL")
            self.assertIn("is_ts_aligned==True", "\n".join(res_bad_ts.details))

    def test_catches_missing_stage1_ablation_and_missing_stage2_cohort_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            m1_path = root / "unified_cleanroom/outputs/stage1/stage1_metrics.json"
            m1 = json.loads(m1_path.read_text(encoding="utf-8"))
            for cname in m1["cohorts"]:
                m1["cohorts"][cname].pop("DuplexOnly", None)
                m1["cohorts"][cname].pop("miRBind2", None)
            m1_path.write_text(json.dumps(m1), encoding="utf-8")

            p2_path = root / "unified_cleanroom/outputs/stage2/stage2_predictions.parquet"
            df2 = pd.read_parquet(p2_path).drop(columns=["is_canonical"])
            df2.to_parquet(p2_path, index=False)

            res = check_t2_3_independent_metric_recomputation(root)
            self.assertEqual(res.status, "FAIL")
            joined = "\n".join(res.details)
            self.assertIn("DuplexOnly", joined)
            self.assertIn("mirbind2", joined.lower())
            self.assertIn("is_canonical", joined)

    def test_catches_unmatched_stage1_cohort_unmatched_stage2_model_and_empty_per_mirna(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            # Documented TargetScan exclusion on full without metric claims must still PASS
            m2_path = root / "unified_cleanroom/outputs/stage2/stage2_metrics.json"
            m2 = json.loads(m2_path.read_text(encoding="utf-8"))
            m2["cohorts"]["full"]["TargetScan_8"] = {"excluded": True, "reason": "unaligned rows"}
            m2_path.write_text(json.dumps(m2), encoding="utf-8")
            self.assertEqual(check_t2_3_independent_metric_recomputation(root).status, "PASS")

            # 1) Move Stage 1 ablations/baselines to a fabricated unmatched cohort
            m1_path = root / "unified_cleanroom/outputs/stage1/stage1_metrics.json"
            m1 = json.loads(m1_path.read_text(encoding="utf-8"))
            fab_models = {}
            for cname in list(m1["cohorts"].keys()):
                for mname in list(m1["cohorts"][cname].keys()):
                    if mname != "NoGraph":
                        fab_models[mname] = m1["cohorts"][cname].pop(mname)
            m1["cohorts"]["FABRICATED_UNMATCHED_COHORT"] = fab_models
            m1_path.write_text(json.dumps(m1), encoding="utf-8")

            # 2) Rename TargetScan_8 -> TargetScan 8.0 in ts_aligned (absent from parquet)
            m2["cohorts"]["ts_aligned"]["TargetScan 8.0"] = m2["cohorts"]["ts_aligned"].pop("TargetScan_8")
            m2_path.write_text(json.dumps(m2), encoding="utf-8")

            # 3) Replace stage2_per_mirna.json with non-matching miRNA key
            pm_path = root / "unified_cleanroom/outputs/stage2/stage2_per_mirna.json"
            pm_path.write_text(json.dumps({"hsa-miR-999-5p": {"GeoTarget_3UTR": {"pearson_r": 0.99}}}), encoding="utf-8")

            res = check_t2_3_independent_metric_recomputation(root)
            self.assertEqual(res.status, "FAIL")
            joined = "\n".join(res.details)
            self.assertIn("FABRICATED_UNMATCHED_COHORT", joined)
            self.assertIn("missing required primary/ablation models", joined)
            self.assertIn("TargetScan 8.0", joined)
            self.assertIn("matched 0 miRNAs", joined)

    def test_catches_stage2_unmatched_cohort_partial_per_mirna_and_empty_metric_dicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            # 1) Unmatched Stage 2 cohort alongside valid ones must FAIL
            m2_path = root / "unified_cleanroom/outputs/stage2/stage2_metrics.json"
            m2 = json.loads(m2_path.read_text(encoding="utf-8"))
            m2["cohorts"]["FABRICATED_UNMATCHED_STAGE2_COHORT"] = {
                "GeoTarget_3UTR": {"pearson_r": 0.9999, "n_samples": 99999.0}
            }
            # Also replace CanonicalSeed & TargetScan_8 (without excluded:true) on full/ts_aligned with {}
            m2["cohorts"]["full"]["CanonicalSeed"] = {}
            m2["cohorts"]["full"]["TargetScan_8"] = {}
            m2["cohorts"]["ts_aligned"]["TargetScan_8"] = {}
            m2_path.write_text(json.dumps(m2), encoding="utf-8")

            # 2) Empty {} metric dict in Stage 1 must FAIL
            m1_path = root / "unified_cleanroom/outputs/stage1/stage1_metrics.json"
            m1 = json.loads(m1_path.read_text(encoding="utf-8"))
            m1["cohorts"]["AGO2_eCLIP_Manakov2022_leftout"]["DuplexOnly"] = {}
            m1_path.write_text(json.dumps(m1), encoding="utf-8")

            # 3) Partial unmatched miRNA alongside valid ones in stage2_per_mirna.json must FAIL
            pm_path = root / "unified_cleanroom/outputs/stage2/stage2_per_mirna.json"
            pm = json.loads(pm_path.read_text(encoding="utf-8"))
            pm["hsa-miR-999-5p_FABRICATED"] = {"GeoTarget_3UTR": {"pearson_r": 0.9999, "n_samples": 100.0}}
            pm_path.write_text(json.dumps(pm), encoding="utf-8")

            res_json = check_t2_3_independent_metric_recomputation(root)
            self.assertEqual(res_json.status, "FAIL")
            joined = "\n".join(res_json.details)
            self.assertIn("FABRICATED_UNMATCHED_STAGE2_COHORT", joined)
            self.assertIn("Stage 1 AGO2_eCLIP_Manakov2022_leftout/DuplexOnly: reported metric dict has 0 verified numeric metrics", joined)
            self.assertIn("Stage 2 full/CanonicalSeed: reported metric dict has 0 verified numeric metrics", joined)
            self.assertIn("Stage 2 full/TargetScan_8:", joined)
            self.assertIn("Stage 2 ts_aligned/TargetScan_8: reported metric dict has 0 verified numeric metrics", joined)
            self.assertIn("hsa-miR-999-5p_FABRICATED", joined)

            # 4) Same partial unmatched miRNA in stage2_per_mirna.csv must FAIL
            pm_path.unlink()
            pm_csv = root / "unified_cleanroom/outputs/stage2/stage2_per_mirna.csv"
            with pm_csv.open("w", encoding="utf-8", newline="") as f:
                fields = [
                    "miRNA",
                    "model",
                    "pearson_r",
                    "spearman_rho",
                    "r2",
                    "rmse",
                    "mae",
                    "binary_repression_auroc",
                    "binary_repression_ap",
                    "n_samples",
                ]
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for mir, mmap in pm.items():
                    for mod, mdict in mmap.items():
                        w.writerow({"miRNA": mir, "model": mod, **mdict})

            res_csv = check_t2_3_independent_metric_recomputation(root)
            self.assertEqual(res_csv.status, "FAIL")
            self.assertIn("hsa-miR-999-5p_FABRICATED", "\n".join(res_csv.details))


if __name__ == "__main__":
    unittest.main()
