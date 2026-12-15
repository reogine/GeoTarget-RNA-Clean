"""Self-tests for Tier 3 LaTeX/PDF integrity, legacy-myth quarantine, and cross-artifact consistency."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from tests_e2e_unified.tier3_docs_and_consistency import (
    _inspect_pdf_pure_python,
    check_t3_1_latex_and_pdf_integrity,
    check_t3_2_legacy_myth_quarantine,
    check_t3_3_cross_artifact_consistency,
)
from tests_e2e_unified.tests_self.fixture_builder import (
    build_minimal_pdf_with_objstm,
    create_clean_synthetic_workspace,
)


class TestTier3DocsAndConsistency(unittest.TestCase):
    def test_clean_fixture_passes_all_tier3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            for fn in (
                check_t3_1_latex_and_pdf_integrity,
                check_t3_2_legacy_myth_quarantine,
                check_t3_3_cross_artifact_consistency,
            ):
                res = fn(root)
                self.assertEqual(res.status, "PASS", msg=f"{res.check_id}: {res.summary} {res.details}")

    def test_t3_1_catches_log_undefined_citation_blg_warning_pdf_qq_and_tab_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            paper_dir = root / "deliverables_unified/paper"
            bad_pdf = build_minimal_pdf_with_objstm(pages=2, stream_text="(See ??) Tj")
            (paper_dir / "main.pdf").write_bytes(bad_pdf)
            (paper_dir / "main.log").write_text(
                "LaTeX Warning: Citation `missing2026' on page 1 undefined.\n"
                f"Output written on main.pdf (2 pages, {len(bad_pdf)} bytes).\n",
                encoding="utf-8",
            )
            (paper_dir / "main.blg").write_text(
                'Warning--I didn\'t find a database entry for "missing2026"\n',
                encoding="utf-8",
            )
            (paper_dir / "main.tex").write_text(
                (paper_dir / "main.tex").read_text(encoding="utf-8") + "\n% note\n\text{corrupted} \textit{it} \theta\n",
                encoding="utf-8",
            )

            res = check_t3_1_latex_and_pdf_integrity(root)
            self.assertEqual(res.status, "FAIL")
            joined = "\n".join(res.details)
            self.assertIn("Undefined citation", joined)
            self.assertIn("Missing BibTeX database entry", joined)
            self.assertIn("(??)", joined)
            self.assertIn("literal <TAB>extit{", joined)
            self.assertIn("literal <TAB>heta", joined)

    def test_t3_1_pdf_qq_escaped_parens_long_string_tj_array_dotted_fig_and_strict_bbl(self) -> None:
        for stream_txt in (
            r"(See Section \(1\) and ??) Tj",
            f"({'A' * 95} ??) Tj",
            "[(?)-15(?)] TJ",
        ):
            pages, has_qq, errs = _inspect_pdf_pure_python(build_minimal_pdf_with_objstm(pages=2, stream_text=stream_txt))
            self.assertEqual(pages, 2)
            self.assertTrue(has_qq, msg=f"Failed to detect (??) in: {stream_txt}")
            self.assertEqual(errs, [])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            (root / "deliverables_unified/figures/fig1.v2.pdf").write_bytes(
                build_minimal_pdf_with_objstm(pages=1, stream_text="(Fig1v2) Tj")
            )
            ptex = root / "deliverables_unified/paper/main.tex"
            ptex.write_text(
                ptex.read_text(encoding="utf-8").replace("../figures/fig1.pdf", "../figures/fig1.v2"),
                encoding="utf-8",
            )
            # Omit .bbl/.blg: passes non-strict, fails --strict
            (root / "deliverables_unified/paper/main.bbl").unlink()
            (root / "deliverables_unified/paper/main.blg").unlink()

            self.assertEqual(check_t3_1_latex_and_pdf_integrity(root, strict=False).status, "PASS")
            res_strict = check_t3_1_latex_and_pdf_integrity(root, strict=True)
            self.assertEqual(res_strict.status, "FAIL")
            self.assertIn("main.bbl", "\n".join(res_strict.details))

    def test_t3_2_quarantine_context_and_rnafm_scoping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            paper_tex = root / "deliverables_unified/paper/main.tex"
            orig = paper_tex.read_text(encoding="utf-8")
            # Allowed: Related Work RNA-FM citation, Limitations with discarded/replaced,
            # and bottom-captioned Discrepancy Audit table
            valid_additions = (
                "\\section{Related Work}\n"
                "Foundation models such as RNA-FM~\\cite{chen2022rnafm} learn single-sequence RNA representations.\n"
                "Unlike RNA-FM~\\cite{chen2022rnafm}, our model uses duplex geometry.\n"
                "\\section{Limitations}\n"
                "Earlier drafts claiming 0.9985 on miRTarBase were discarded and replaced.\n"
                "\\begin{table}[t]\n"
                "\\begin{tabular}{lc}\n"
                "miRTarBase AUPRC & 0.9985 \\\\\n"
                "\\end{tabular}\n"
                "\\caption{Discrepancy Audit of Retired Claims}\n"
                "\\end{table}\n"
            )
            paper_tex.write_text(orig.replace("\\end{document}", valid_additions + "\\end{document}"), encoding="utf-8")
            res_ok = check_t3_2_legacy_myth_quarantine(root)
            self.assertEqual(res_ok.status, "PASS", msg=res_ok.details)

            # Generic word "synthetic" must NOT whitelist an active 0.9985 claim
            paper_tex.write_text(
                orig.replace(
                    "\\end{document}",
                    "\\section{Results}\nUnlike synthetic benchmarks, our model achieves 0.9985 AUROC on miRTarBase.\n"
                    "Our Stage 1 pipeline distills from the RNA-FM teacher.\n\\end{document}",
                ),
                encoding="utf-8",
            )
            res_bad_p = check_t3_2_legacy_myth_quarantine(root)
            self.assertEqual(res_bad_p.status, "FAIL")
            joined_p = "\n".join(res_bad_p.details)
            self.assertIn("0.9985", joined_p)
            self.assertIn("RNA-FM active claim", joined_p)

            # Unquarantined active claim in blueprint must FAIL
            bp = root / "deliverables_unified/blueprint/PAPER_BLUEPRINT.md"
            bp.write_text(
                bp.read_text(encoding="utf-8")
                + "\nOur model uses p22[:, 20:22] PhyloP conservation channels and achieves 0.9985 APS.\n",
                encoding="utf-8",
            )
            res_bad = check_t3_2_legacy_myth_quarantine(root)
            self.assertEqual(res_bad.status, "FAIL")
            joined = "\n".join(res_bad.details)
            self.assertIn("0.9985", joined)
            self.assertIn("PhyloP", joined)

    def test_t3_3_catches_provenance_drift_empty_filter_3e4_table_drift_and_uncommatized_n(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            # Add dotted JSON key ("TargetScan 8.0") and benign non-result table / p < 0.001 / B = 2,000
            s2_path = root / "unified_cleanroom/outputs/stage2/stage2_metrics.json"
            s2_data = json.loads(s2_path.read_text(encoding="utf-8"))
            ts_val = s2_data["cohorts"]["ts_aligned"]["TargetScan_8"]["pearson_r"]
            s2_data["cohorts"]["full"]["TargetScan 8.0"] = {"pearson_r": ts_val}
            s2_path.write_text(json.dumps(s2_data), encoding="utf-8")

            prov_path = root / "deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv"
            with prov_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            rows.append(
                {
                    "claim_id": "CLM_003",
                    "deliverable": "paper",
                    "location": "Section 3",
                    "metric_name": "pearson_r",
                    "reported_value": f"{ts_val:.4f}",
                    "precision_dp": "4",
                    "source_artifact": "unified_cleanroom/outputs/stage2/stage2_metrics.json",
                    "source_key": "cohorts.full.TargetScan 8.0.pearson_r",
                }
            )
            with prov_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            paper_tex = root / "deliverables_unified/paper/main.tex"
            extra_tex = (
                f"TargetScan 8.0 $r = {ts_val:.4f}$ ($p < 0.001$).\n"
                "\\begin{table}[t]\n"
                "\\begin{tabular}{lc}\n"
                "Learning rate & 0.0005 \\\\\n"
                "Bootstrap B & 2,000 \\\\\n"
                "\\end{tabular}\n"
                "\\caption{Hyperparameter and Bootstrap Configuration}\n"
                "\\end{table}\n"
                "\\begin{table}[t]\n"
                "\\caption{Statistical Significance Notes}\n"
                "\\begin{tabular}{lc}\n"
                "p-value threshold & 0.001 \\\\\n"
                "Bootstrap B & 2,000 \\\\\n"
                "\\end{tabular}\n"
                "\\end{table}\n"
            )
            paper_tex.write_text(
                paper_tex.read_text(encoding="utf-8").replace("\\end{document}", extra_tex + "\\end{document}"),
                encoding="utf-8",
            )
            res_ok = check_t3_3_cross_artifact_consistency(root)
            self.assertEqual(res_ok.status, "PASS", msg=res_ok.details)

            # Now inject: 3e-4 drift in tab1.tex, un-commatized 99999 in tab1.tex, and empty tabular filter
            tab1 = root / "deliverables_unified/tables/tab1.tex"
            orig_tab1 = tab1.read_text(encoding="utf-8")
            aps_val = float(rows[0]["reported_value"])
            drifted = f"{aps_val + 0.0003:.4f}"
            tab1.write_text(
                orig_tab1.replace(rows[0]["reported_value"], drifted).replace("\\end{tabular}", "N & 99999 \\\\\n\\end{tabular}"),
                encoding="utf-8",
            )
            rows.append(
                {
                    "claim_id": "CLM_EMPTY",
                    "deliverable": "paper",
                    "location": "Table 1",
                    "metric_name": "aps",
                    "reported_value": "0.9999",
                    "precision_dp": "4",
                    "source_artifact": "unified_cleanroom/outputs/stage1/stage1_predictions.parquet",
                    "source_key": "column=prob_NoGraph;filter=dataset==NONEXISTENT;agg=mean",
                }
            )
            with prov_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            res_bad = check_t3_3_cross_artifact_consistency(root)
            self.assertEqual(res_bad.status, "FAIL")
            joined = "\n".join(res_bad.details)
            self.assertIn("CLM_EMPTY", joined)
            self.assertIn(drifted, joined)
            self.assertIn("99999", joined)

    def test_t3_1_pdf_bt_et_ignores_literal_et_and_t3_2_rnafm_scoping_and_t3_3_manakov_et_al_bool(self) -> None:
        # 1) PDF literal string containing standalone word 'ET' before '??' must still detect (??)
        pages, has_qq, errs = _inspect_pdf_pure_python(
            build_minimal_pdf_with_objstm(pages=2, stream_text="(foo ET bar ??) Tj")
        )
        self.assertEqual(pages, 2)
        self.assertTrue(has_qq)
        self.assertEqual(errs, [])

        _, has_qq_clean, _ = _inspect_pdf_pure_python(
            build_minimal_pdf_with_objstm(pages=2, stream_text="(foo ET bar) Tj")
        )
        self.assertFalse(has_qq_clean)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)

            # 2) T3.2: Related Work 'embeddings used' passes; 'Unlike prior CNNs, our GeoTarget Stage 1 uses RNA-FM' fails
            paper_tex = root / "deliverables_unified/paper/main.tex"
            orig_tex = paper_tex.read_text(encoding="utf-8")
            rw_text = (
                "\\section{Related Work}\n"
                "Chen et al. introduced RNA-FM, providing pretrained embeddings used for RNA structure tasks.\n"
            )
            paper_tex.write_text(orig_tex.replace("\\end{document}", rw_text + "\\end{document}"), encoding="utf-8")
            self.assertEqual(check_t3_2_legacy_myth_quarantine(root).status, "PASS")

            bypass_text = (
                "\\section{Methods}\n"
                "Unlike prior CNNs, our GeoTarget Stage 1 uses RNA-FM embeddings.\n"
            )
            paper_tex.write_text(orig_tex.replace("\\end{document}", bypass_text + "\\end{document}"), encoding="utf-8")
            res_t32_bad = check_t3_2_legacy_myth_quarantine(root)
            self.assertEqual(res_t32_bad.status, "FAIL")
            self.assertIn("RNA-FM active claim", "\n".join(res_t32_bad.details))

            # Restore clean paper_tex and test T3.3 --strict with 'Manakov et al. (2022)'
            paper_tex.write_text(orig_tex, encoding="utf-8")
            tab1 = root / "deliverables_unified/tables/tab1.tex"
            tab1.write_text(
                tab1.read_text(encoding="utf-8").replace("Stage1 APS", "Manakov et al. (2022) APS"),
                encoding="utf-8",
            )
            res_t33_ok = check_t3_3_cross_artifact_consistency(root, strict=True)
            self.assertEqual(res_t33_ok.status, "PASS", msg=res_t33_ok.details)

            # T3.3 must reject JSON bool coercion (True -> 1.0)
            s1_path = root / "unified_cleanroom/outputs/stage1/stage1_metrics.json"
            s1_data = json.loads(s1_path.read_text(encoding="utf-8"))
            s1_data["cohorts"]["AGO2_eCLIP_Manakov2022_leftout"]["NoGraph"]["is_clean"] = True
            s1_path.write_text(json.dumps(s1_data), encoding="utf-8")

            prov_path = root / "deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv"
            with prov_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            rows.append(
                {
                    "claim_id": "CLM_BOOL",
                    "deliverable": "blueprint",
                    "location": "Section 1",
                    "metric_name": "flag",
                    "reported_value": "1.0",
                    "precision_dp": "1",
                    "source_artifact": "unified_cleanroom/outputs/stage1/stage1_metrics.json",
                    "source_key": "cohorts.AGO2_eCLIP_Manakov2022_leftout.NoGraph.is_clean",
                }
            )
            with prov_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            res_bool = check_t3_3_cross_artifact_consistency(root, strict=True)
            self.assertEqual(res_bool.status, "FAIL")
            self.assertIn("Boolean JSON value", "\n".join(res_bool.details))

    def test_t3_2_catches_stage1_uses_rnafm_features_in_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_clean_synthetic_workspace(root)
            paper_tex = root / "deliverables_unified/paper/main.tex"
            orig_tex = paper_tex.read_text(encoding="utf-8")

            rw_text = (
                "\\section{Related Work}\n"
                "Chen et al. introduced RNA-FM, providing pretrained embeddings used for RNA structure tasks.\n"
            )
            paper_tex.write_text(orig_tex.replace("\\end{document}", rw_text + "\\end{document}"), encoding="utf-8")
            self.assertEqual(check_t3_2_legacy_myth_quarantine(root).status, "PASS")

            bad_text = (
                "\\section{Methods}\n"
                "Stage 1 uses RNA-FM features in training.\n"
            )
            paper_tex.write_text(orig_tex.replace("\\end{document}", bad_text + "\\end{document}"), encoding="utf-8")
            res_bad = check_t3_2_legacy_myth_quarantine(root)
            self.assertEqual(res_bad.status, "FAIL")
            self.assertIn("RNA-FM active claim", "\n".join(res_bad.details))


if __name__ == "__main__":
    unittest.main()
