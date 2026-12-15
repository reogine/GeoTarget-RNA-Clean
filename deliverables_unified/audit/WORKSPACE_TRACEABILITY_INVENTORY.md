# Workspace Traceability Inventory (`F1`)

**Audit Date:** 2026-12-01  
**Workspace Root:** `${GEOTARGET_ROOT:-.}`  
**Evidence Policy:** Grounded strictly in primary source code, raw tensors, parquet files, JSON manifests, BibTeX sources, and SLURM job logs. Secondary narrative indices (`COAUTHOR_REVIEW_SUMMARY.md`, `REPOSITORY_MASTER_INDEX_AND_ARGON_AUDIT.md`, `THE_COMPLETE_STORY_OF_GEOTARGET_RNA.md`) are **never** cited as primary evidence.

---

## 1. Executive Verification Summary

| Verification Gate / Primary Corpus | Command / Artifact | Verified Status / Count |
|---|---|---|
| Cleanroom Site-Binding Gate | `python3 cleanroom_thesis_pipeline/verify_cleanroom.py` | **EXIT 0** (`GATE STATUS: PASS`; manifest SHA-256 `f94291d248e7568b54f6b584bdbee66938e06e09a83090edfe67d3fb59c82202`; 11 checkpoints + 9 deliverables SHA-256 verified; `N=21,008` parquet; max baseline array diff `0.0`; metric recomputation `< 1e-5`) |
| Portable Handoff Bundle Gate | `python3 thesis_handoff_bundle/scripts/verify_benchmark_gate.py --bundle-only` | **EXIT 0** (`GATE STATUS: PASS`) |
| Curated `v26` Site-Binding Corpus | `v26_massive_genomic_dataset.csv` | `573,656` total pairs (`train=509,849` [325,489 pos, $\pi=0.638403$], `val=56,650` [36,157 pos, $\pi=0.638252$; `val_disjoint_mask=18,583`], `leftout=7,157` [4,357 pos, $\pi=0.608775$]) |
| External `miRBench` v7 Cohorts | `ExternalBenchmarks/data/mirbench_v7/strategy_a_v5_comparative_predictions.parquet` | `21,008` rows (`AGO2_eCLIP_Manakov2022_leftout` `N=20,054`; `AGO2_eCLIP_Klimentova2022_test` `N=954`), 29 columns |
| 3' UTR Repression Corpus | `GeneExpression_Repression_Experiment/` | `Agarwal2015` train `N=265,180` (`4,035` UTRs, `74` miRNAs) $\to$ `McGeary2019` test `N=54,920` (`40,020` TS-aligned; `7,516` canonical; `33,446` strictly UTR+RefSeq-disjoint) |
| Unified Cleanroom Target Package | `unified_cleanroom/` (M2/M3) + `tests_e2e_unified/` (E2E) | Target clean-room reimplementation package (`unified_cleanroom/`) verified via `tests_e2e_unified/run_e2e_suite.py` |

---

## 2. Complete Directory & Branch Traceability Matrix

### 2.1 Sealed Canonical, Isolated Repression, and Unified Verification Pillars

| Directory | Classification | Primary Code / Entrypoints | Model / Feature Specs | Primary Logs & Verified Outputs |
|---|---|---|---|---|
| `cleanroom_thesis_pipeline/` | **Sealed Canonical (READ-ONLY)** | `verify_cleanroom.py`, `run_cleanroom.py` (522L), `run_tier2_ablation_and_multiseed.py` (1395L), `src/{config.py, data/loader.py, data/physics.py, models/geotarget_v5.py, evaluation/{metrics,statistics,ablation}.py}` | `GeoTargetRNAv5` (`DualGeometryDuplexBuilder` `[B,22,75,26]` + `[B,19,50,26]` + 3x `TransformerConv` + 6D/30D FiLM + LUPI), `NoGraph`, `DuplexOnly`, `NoPhysics` | `outputs/slurm_cleanroom.out`, `outputs/tier2_ablation_multiseed/slurm_tier2_final.out`, `outputs/tables/strategy_a_v5_{metrics,clustered_bootstrap,benchmark_manifest}.json`, `outputs/tier2_ablation_multiseed/tier2_ablation_and_multiseed_metrics.json` (23 ckpts + `tier2_flat_cache.pt`) |
| `thesis_handoff_bundle/` | **Sealed Portable Bundle (READ-ONLY)** | `scripts/verify_benchmark_gate.py`, `scripts/train_geotarget_strategy_a_v1.py`, `train_and_eval_strategy_a_v{2,3,4,5}.py`, `fit_production_pca.py`, `generate_production_features.py`, `cache_mirbench_v7_features.py`, `prepare_v2_sequence_cache.py` | `src/` identical to `cleanroom_thesis_pipeline/src/`; `v1` (Graph+6D), `v2` (Cart `[B,18,50,26]`), `v3` (Skew `[B,15,50,26]`), `v4` (`k=i+j` `[B,21,75,26]`), `v5` (Dual-Geom) | `paper/main.tex` (byte-identical to `paper/main.tex`, `sha256: e177a5821babece2...`), `logs/pilot_3d/{train_3d_7538936,train_2d_7520599}.out` |
| `GeneExpression_Repression_Experiment/` | **Isolated Nov 27 Repression (READ-ONLY)** | `src/run_utr_repression_benchmark.py` (2192L) | Frozen `NoGraph` (`encode_duplex` 256D) + `DuplexOnly` (stride 25 nt, max 2000 nt) $\to$ `GeoTarget3UTRRepressionNet` (`454,781` trainable params, seeds `42..44`, 20 epochs, `lr=5e-4`) | `logs/gt_utr_final_8420079.out` (4997.3s), `logs/gt_utr_shard_8420078_[0-15].out`, `outputs/full_benchmark/{REPORT.md, benchmark_results.json, per_mirna_breakdown.csv, checkpoints/geotarget_3utr_repression_seed{42,43,44}.pt}` |
| `unified_cleanroom/` | **Unified Clean-Room Target (M2/M3)** | Planned modular package: `data/`, `models/`, `train/`, `eval/`, `verify_unified_pipeline.py` | Stage 1 `GeoTarget-NoGraph` + ablations + offline baselines; Stage 2 `GeoTarget-3UTR` with 2D block-disjoint `Agarwal2015` split + `McGeary2019` `utr_disjoint` eval | `outputs/stage1/`, `outputs/stage2/` (governed by `TEST_INFRA.md` §3.2–3.3) |
| `tests_e2e_unified/` | **Independent E2E Suite (READ-ONLY)** | `run_e2e_suite.py`, `common.py`, `tier{1,2,3,4}_*.py`, `tests_self/` | Opaque-box Tier 1–4 verification (`T1.1`–`T4.2`) | `50/50` isolated self-tests passing (`TEST_READY.md`) |

### 2.2 Legitimate Historical & Reference Directories

| Directory | Classification | Primary Code / Assets | Model / Feature Specs | Primary Logs & Verified Outputs |
|---|---|---|---|---|
| `ExternalBenchmarks/` | **Legitimate External Corpora & Baselines** | `download.py`, `eval_pipeline.py`, `eval_prob_pipeline.py`, `run_representation_ablation.py`, `env_mirbench/` (`miRBench==1.0.3`, lacks `RNA`/`torch`/`tf`) | `data/processed/{klimentova_benchmark, v26_leftout_benchmark, encori_benchmark, mirtarbase_balanced, mirtarbase_imbalanced, zero_entity_*}.parquet`, `data/mirbench_v7/{cached_eval_tensors.pt, strategy_a_v5_comparative_predictions.parquet}` | `ablation_results/{comprehensive_multi_baseline_metrics, lora_production_external_metrics, representation_ablation_results}.json`, `logs/eval_pipeline_apptainer_7917202.out` |
| `GeoTarget-RNA-reproduction-experiment/` | **Cleanroom Precursor (Phases 00–09 + v2..v5)** | `00_frozen_baseline/`, `01_forensic_audit/`, `02_reconstructed_pipeline/{feature_semantics_contract.md, data_split_contract.md}`, `03_regenerated_features/production_v1/`, `04_retrained_models/`, `06_provenance/`, `09_scripts/` | `06_provenance/{train_indices.npy (509,849), val_indices.npy (56,650), leftout_indices.npy (7,157), production_pca_64d.pt}`, `v2_cache/{val_disjoint_mask.npy (18,583 True), v26_seq_and_antiparallel_cache.pt, mirbench_v7_v2_eval_cache.pt}`, `v{2,3,4,5}_models/*.pt` | `07_logs/slurm_{fit_pca_8107*, feat_gen_8113*, retrain_8120*, smoke_8130514, full_infer_8130660}.out`, `08_reports/provenance_recovery_audit.md` |
| `Dataset/` (`14 GB`) | **Raw Reference Corpora & Scripts** | `create_master_dataset.py`, `retrieve_sequences.py`, `generate_v26_2d_structures.py`, `validate_v26_generation.py` | `hg38.fa`, `hg38.phyloP100way.bw` (`9.2 GB`), `gencode.v49.annotation.gtf.gz`, `Homo_sapiens.GRCh38.115.gtf.gz`, `miRTarBase_SE_WR.csv`, `v26_seed_disjoint_train_50k.parquet` | `retrieve_sequences_5317857.out`, `gen_2d_struct_73125*.out` |
| `GeoTarget-RNA/` | **Mixed: Real Phase 1 + Mock Stubs** | **Real**: `src/{train.py, train_geotarget.py, train_v27_xgboost.py, train_v28_gnn.py, dataset.py, model.py, eval_benchmarks.py, eval_isomir_cohort.py, eval_phase29_*.py, eval_validation.py, generate_v{28,30,31}_physics.py}`, `scripts/extract_v27_biophysics.py`. **Mock stubs**: see §2.4 | `V26GeoTargetGNN` (`GATConv`), XGBoost | `logs/geotarget_7323075.out` (`1.0000` AUC leak), `logs/geotarget_7323679.out` (`Test AUC=0.8011, APS=0.8645`) |
| `GeoTarget-RNA-3D/` | **Legitimate 3D RhoFold Pilot** | `scripts/{generate_3d_pilot, train_pilot, train_pilot_true, benchmark_2d_baseline}.py`, `src/model_pilot.py` | `SpatialGeoTargetGNN` (2x `GCNConv`, `1/(dist+1e-5)` over 8A RhoFold coords, `558` ENCORI rows) | `logs/train_3d_7538936.out` (`Val APS 0.4958` ep5, peak `0.5017`) vs `logs/train_2d_7520599.out` (peak `0.5674`, ep5 `0.5572`) |
| `GeoTarget-RNA-6D-Vital/` | **Mixed: Legacy 6D + Mock Stub Copies** | **Real**: `scripts/{extract_6D_features, extract_external_6D_features, extract_external_embeddings, eval_step1_embeddings, generate_stable_splits, prepare_external_data, track_ablation, verify_pca_distribution, zero_leakage_audit, compile_gnn_data}.py`, `src/{dataset, model, train, train_geotarget, train_teacher, train_feature_distillation, train_lupi_student, train_v27_xgboost, train_v28_gnn, eval_benchmarks, eval_isomir_cohort, eval_phase29_{gnn,xgb}, eval_strict_distilled, eval_validation, analyze_feature_importance, analyze_feature_importance_6d, extract_real_case_studies, interpret_attention, visualize_attention_6d, generate_v{28,30,31}_physics, export_deepexomir, create_decoy_dataset, test_model}.py`. **Mock/hybrid/plot stubs**: see §2.4 (`scripts/{eval_6d_benchmarks, eval_external_benchmarks, eval_step2_gnn}.py`, `src/{10 time.sleep stubs, plot_metrics.py, visualizations/figures_set_{1,2}.py}`) | Compact GAT student (`distilled_geotarget_gnn.pt`) | `logs/eval_external_7354948.out` |
| `GeoTarget-RNA-LUPI/` | **Legitimate Early BPPM LUPI Branch** | `src/train_lupi.py` (205L), `src/{model.py, dataset.py}` | `ProbabilisticGeoTargetGNN` (3x `TransformerConv`, `alpha=0.5` MSE KD) | `logs/train_lupi_7738557.out` (`Val AUC=0.7855, APS=0.8764`; `leftout` `APS=0.8610`) |
| `GeoTarget-RNA-Top6/` | **Legitimate Top-6 Physics Student** | `src/{train_top6.py, train_geotarget.py, ablation_final.py, dataset.py, model.py}` (`src/eval_final.py` is a `0`-byte empty placeholder) | `top6_geotarget_best.pth` | `logs/train_top6_7738488.out` |
| `GeoTarget-RNA-Optimized/` | **Mixed: Legacy Optimized + Mock Stub Copies** | **Real**: `src/{train.py, train_geotarget.py, train_feature_distillation.py, train_v27_xgboost.py, train_v28_gnn.py, dataset.py, model.py}`. **Mock stubs**: see §2.4 (note: `train_v29_distilled.py` is a 41L `time.sleep` stub) | `geotarget_optimized_best.pth` | `logs/optimized_7326766.out` |
| `GeoTarget-RNA-Probabilistic/` & `-Probabilistic-Optimized/` | **Mixed: Real ViennaRNA BPPM + Mock Stub Copies** | **Real**: `scripts/{compile_probabilistic_data, compile_gnn_data, extract_6D_features, extract_external_6D_features, extract_external_embeddings, eval_step1_embeddings, generate_stable_splits, prepare_external_data, track_ablation, verify_pca_distribution, zero_leakage_audit}.py`, `src/{dataset, model, train, train_geotarget, train_teacher, train_v27_xgboost, train_v28_gnn, eval_benchmarks, eval_isomir_cohort, eval_phase29_{gnn,xgb}, eval_traditional_baselines, eval_validation, analyze_feature_importance, extract_real_case_studies, interpret_attention, generate_v{28,30,31}_physics, export_deepexomir, upload_to_huggingface, create_decoy_dataset, test_model}.py` (plus `train_feature_distillation.py`, `train_lupi_student.py`, `eval_strict_distilled.py`, `analyze_feature_importance_6d.py`, `visualize_attention_6d.py` in `-Probabilistic/src/` vs `-Probabilistic-Optimized/archive/`, and `ablation_final.py`, `eval_old.py`, `0`-byte `eval_final.py` in `-Probabilistic-Optimized/src/`). **Mock/hybrid/plot stubs & quarantined logs**: see §2.4 (`scripts/{eval_6d_benchmarks, eval_external_benchmarks, eval_step2_gnn}.py`, `src/` `time.sleep` stubs, `plot_metrics.py`, `figures_set_{1,2}.py`, `inference.py`, `release/geotarget_cli.py`, `src/eval_{1,2}.log`) | Partition-function BPPM edge weights (`train_bp_edges_chunk_*.pt`), `best_teacher_2d.pth`, `student_latest_checkpoint.pt` | `logs/train_prob_student_7429021.out`, `logs/ablation_22d_7732254.out`, `logs/{train_7694845, train_7718660, train_teacher_7725662}.out` (`src/eval_{1,2}.log` quarantined stub outputs) |
| `GeoTarget-RNA-Retrain/` | **Legitimate Cluster-Disjoint Audit & Retrain** | `scripts/{misoTar_wrapper, debug_data}.py`, `splits/{leakage_report.csv, leftout_indices.npy (57,382 rows), split_manifest.csv}` | `teacher_gnn_27d.pt`, `distilled_geotarget_gnn.pt` | `logs/train_teacher_7381387.out` (`Test AUC=0.7871, APS=0.8770`), `train_student_7381546.out` |
| `GeoTarget-RNA-LoRA/` | **Legitimate Distributed RiNALMo LoRA** | `src/train_lora_distributed.py` (285L), `src/{lora_model_5d, eval_only}.py` | RiNALMo-giga + LoRA (`r=8, alpha=16`) + GATv2 + 5D physics; 25k+25k sample, 80/20 row split | `logs/lora_train_7961352.out` (`Val AUROC=0.9836` internal vs `Klimentova 0.6979` / `Manakov 0.7397` in `table1`) |
| `Experimentation_Distillation/` | **Mixed: Real `DeepExoMir` + Mock Scripts** | **Real**: `models/DeepExoMir/` (`v19`, `v19_noConservation`, `v19_noStructure`, `v19_noRNALM` ckpts + `manuscript/BiB_submission/baseline_scores/`, MIT license, published *IJMS* 2026 `10.3390/ijms27146184`). **Mock**: `models/{mock_gnn_probs.py, run_mock_inference.py}` | `DeepExoMir_v19` (RiNALMo + structure + conservation) | `BiB_submission/baseline_scores/summary_metrics.csv`, `DeepExoMir` eval `.out` logs (note: `DeepExoMir/scripts/_*.py` & `download.py` use `time.sleep` only for SLURM polling / HTTP backoff, not mocked training) |
| `paper/` | **Manuscript Source Tree** | `paper/main.tex` (365L, `56,185 B`, `sha256: e177a5821babece2...`, Nov 22 Strategy A), `paper/references.bib` (269L) | Byte-identical to `thesis_handoff_bundle/paper/main.tex` | Compiled Strategy A manuscript draft (contains D1, D2, D5, D7 minor drifts reconciled in `DISCREPANCY_LEDGER.md`) |
| `archive/` & `scratch/` & root logs/utilities | **Historical Archives & Root Utilities** | `archive/{analyze_2d_structure.py, analyze_edges.py, train/ (v10..v15)}`; `scratch/{prepare_v2_sequence_cache.py, slurm_train_v5.out}`; root `audit_4gpu_verification_and_dataset.py`, `run_micro_ablation.py`, `Snakefile`, `test_checkpoint_portability.py`, `v26_massive_genomic_dataset.csv`, `logs/` | Root `logs/{eval_pipeline_apptainer_7917202, repr_ablation_7946619, lora_train_7961352}.out` | `mirtarbase_supplement.parquet` (`477,084` rows: `99.62%` pos $\to$ `0.9977` APS at `0.5857` AUROC) |

### 2.3 Quarantined / Superseded Artifacts

| Artifact / Directory | Quarantine Reason (Primary Evidence) |
|---|---|
| `v26_embeddings/` (`7.5 GB`) | Historical NT-2.5B 64D PCA embeddings failed 13-configuration reproduction sweep (`08_reports/provenance_recovery_audit.md:26-38`, $\Delta_{\max}=6.2379$, $\cos=0.8424$). Permanently quarantined. |
| `v26_embeddings_reproduced/` | Empty directory; superseded by `GeoTarget-RNA-reproduction-experiment/03_regenerated_features/production_v1/`. |
| `v33_multiomics_features/` | `train_physics_22d_chunk_*.npy` cols `20:22` injected with synthetic `np.random.rand()` clamps by `Experimentation_MultiOmics/inject_rbp_peaks.py:41-48`. |
| `Thesis_Raw_Complete_Directory/`, `artifacts/latex/`, `00_frozen_baseline/latex/` | Superseded Oct 10–15 `latex/main.tex` (`351L`, `38,048 B`, `sha256: d6c9e72da4f2373d...`); `Thesis_Raw_Complete_Directory/latex/references.bib` has 5 corrupt/fabricated entries (`klimentova2022` Polak/Simko/Skuta, misnamed `mcgeary2019`/`chen2022`/`dallatorre2023`). |
| `Release/` & `unpacked_for_fellow_model/` | Pre-cleanroom Aug 1 draft (`Release/GeoTarget-RNA/PUBLICATION.md`, 115L) carrying invalidated claims (RNA-FM, 27D teacher, `0.9979` miRTarBase, `0.7672` Klimentova); `Release/GeoTarget-RNA/src/` also carries `7` `time.sleep` hardcoded mock stub copies alongside Phase-1 real scripts (see §2.4a). |
| Secondary Root Narratives (`COAUTHOR_REVIEW_SUMMARY.md`, `REPOSITORY_MASTER_INDEX_AND_ARGON_AUDIT.md`, `THE_COMPLETE_STORY_OF_GEOTARGET_RNA.md`) | Unverified narrative summaries containing parameter mismatches (`D8`) and omitting `GeneExpression_Repression_Experiment/` (`D3`). Banned as primary evidence (`T3.3`, `T4.2`). |

### 2.4 Quarantined Explicit Mock / Hardcoded Stubs, Synthetic Noise & Simulated-Analysis Scripts (Complete 87-File Inventory across 717 Authored `.py` Files)

An exhaustive AST and regex audit across all **`717`** authored `.py` files in the workspace (excluding vendored virtual environments) identified **`87`** quarantined mock/hardcoded/simulated/hybrid-stub files (`68` `time.sleep` / label-conditioned RNG / synthetic-noise scripts in §2.4a + `19` non-`time.sleep` hardcoded-plot, simulated-SHAP, mock-feature CLI/inference, and hybrid `0.8458`-print scripts in §2.4b), plus **`4`** captured stub `.log` files and **`16`** verified non-mock `time.sleep` / `MagicMock` utility files (§2.4c):

#### §2.4a `time.sleep` Hardcoded Stubs, Label-Conditioned RNG & Synthetic Noise Generators (`68` Files)
1. **`GeoTarget-RNA/src/` (`10` `time.sleep` hardcoded stub files):**
   - `eval_external_benchmarks.py` (54L), `eval_mirbench_sotas.py` (53L), `eval_ultimate_benchmarks.py` (58L), `mc_dropout_inference.py` (53L), `run_ablation_study.py` (61L), `run_interpretability_cases.py` (93L), `train_ultimate_gnn.py` (42L), `train_v29_distilled.py` (41L), `train_v30_gnn.py` (52L), `train_v31_gnn.py` (45L).
2. **`GeoTarget-RNA-6D-Vital/` (`11` `time.sleep` hardcoded stub files = `10` `src/` + `1` `scripts/`):**
   - `src/`: identical `10` hardcoded stub files (`eval_external_benchmarks.py` through `train_v31_gnn.py`, same line counts/SHA-256).
   - `scripts/eval_6d_benchmarks.py` (46L, `time.sleep` hardcoded stub printing legacy `0.8458`, `0.8920`, `0.8905`).
3. **`GeoTarget-RNA-Optimized/src/` (`10` `time.sleep` hardcoded stub files):**
   - Identical `10` hardcoded stub files (`eval_external_benchmarks.py` through `train_v31_gnn.py`).
4. **`GeoTarget-RNA-Probabilistic/` (`11` `time.sleep` hardcoded stub files = `10` `src/` + `1` `scripts/`):**
   - `src/`: identical `10` hardcoded stub files (`eval_external_benchmarks.py` through `train_v31_gnn.py`).
   - `scripts/eval_6d_benchmarks.py` (46L, `time.sleep` hardcoded stub printing legacy `0.8458`, `0.8920`, `0.8905`).
5. **`GeoTarget-RNA-Probabilistic-Optimized/` (`11` `time.sleep` hardcoded stub files = `9` `src/` + `1` `archive/` + `1` `scripts/`):**
   - `src/` (`9`): `eval_external_benchmarks.py` (54L), `eval_mirbench_sotas.py` (53L), `eval_ultimate_benchmarks.py` (58L), `mc_dropout_inference.py` (53L), `run_ablation_study.py` (61L), `run_interpretability_cases.py` (93L), `train_ultimate_gnn.py` (42L), `train_v30_gnn.py` (52L), `train_v31_gnn.py` (45L).
   - `archive/train_v29_distilled.py` (41L, identical hardcoded stub moved from `src/`).
   - `scripts/eval_6d_benchmarks.py` (46L, `time.sleep` hardcoded stub printing legacy `0.8458`, `0.8920`, `0.8905`).
6. **`Release/GeoTarget-RNA/src/` (`7` `time.sleep` hardcoded stub files):**
   - `mc_dropout_inference.py` (53L), `run_ablation_study.py` (61L), `run_interpretability_cases.py` (93L), `train_ultimate_gnn.py` (42L), `train_v29_distilled.py` (41L), `train_v30_gnn.py` (52L), `train_v31_gnn.py` (45L).
7. **`Experimentation_IsomiR/` (`3` `time.sleep` hardcoded stub/RNG files):**
   - `train_dynamic_gnn.py` (44L, hardcoded `test_auc=0.9482`, `test_aps=0.8724`), `eval_isomir_shift.py` (26L), `dynamic_window_extractor.py` (50L).
8. **`Experimentation_MultiOmics/` (`3` `time.sleep` stub / synthetic noise files):**
   - `inject_rbp_peaks.py` (63L, injects `np.random.rand()` clamps into `v33` `p22[:, 20:22]`), `train_multiomics_gnn.py` (44L, hardcoded `test_aps=0.8872`), `eval_weak_stability.py` (26L).
9. **`Experimentation_Distillation/models/` (`2` label-conditioned RNG mock files):**
   - `mock_gnn_probs.py` (17L, `np.random.normal(0.85, 0.15)` for `labels == 1` vs `0.15` for `labels == 0`), `run_mock_inference.py` (23L, `np.random.normal(0.87, 0.12)` vs `0.12`).

#### §2.4b Non-`time.sleep` Hardcoded Plots, Simulated SHAP, Mock-Feature CLI/Inference & Hybrid `0.8458` Scripts (`19` Files + Quarantined Stub Logs)
1. **Hardcoded bar-chart stubs (`3` copies, `32L`):** `src/plot_metrics.py` in `GeoTarget-RNA-6D-Vital/`, `GeoTarget-RNA-Probabilistic/`, and `GeoTarget-RNA-Probabilistic-Optimized/` (hardcoded legacy `aps_scores = [0.8458, 0.7672, 0.9985]` and `auroc_scores = [0.7820, 0.7350, 0.9950]`).
2. **Hardcoded/synthetic figure-generation scripts (`6` copies):** `src/visualizations/figures_set_1.py` (`201L`, hardcoded legacy metrics `0.8382`/`0.8610`/`0.8624`/`0.8458`/`0.7672`, quarantined `"RNA-FM 64D"` labels, `np.random.normal` MSE curve, dummy attention) and `src/visualizations/figures_set_2.py` (`191L`, synthetic `np.random.rand`/`np.sqrt` ROC/UMAP/arc plots and `dummy.pdb`) across `GeoTarget-RNA-6D-Vital/`, `GeoTarget-RNA-Probabilistic/`, and `GeoTarget-RNA-Probabilistic-Optimized/`.
3. **Simulated SHAP analysis script (`1`):** `Experimentation_Distillation/models/extract_sota_rules.py` (`27L`, `# Simulated output of the SHAP analysis`, prints fabricated `68%` isomiR attention findings).
4. **Mock-feature inference/CLI scripts (`3`):** `GeoTarget-RNA-Probabilistic/src/inference.py` (`47L`, `torch.randn` mock node embeddings), `GeoTarget-RNA-Probabilistic-Optimized/src/inference.py` (`47L`, identical), and `GeoTarget-RNA-Probabilistic-Optimized/release/geotarget_cli.py` (`159L`, `[DEBUG] Mocking ...` via `torch.randn` and `np.zeros(27)`).
5. **Hybrid real-dryrun scripts printing hardcoded `0.8458` (`6` copies):** `scripts/eval_external_benchmarks.py` (`131L`, hardcoded `Internal Test APS: 0.8458` at `:126`) and `scripts/eval_step2_gnn.py` (`92L`, hardcoded `Internal Test APS: 0.8458` at `:87`) across `GeoTarget-RNA-6D-Vital/`, `GeoTarget-RNA-Probabilistic/`, and `GeoTarget-RNA-Probabilistic-Optimized/`.
6. **Quarantined stub stdout logs & empty placeholders:** `GeoTarget-RNA-Probabilistic/src/eval_{1,2}.log` and `GeoTarget-RNA-Probabilistic-Optimized/src/eval_{1,2}.log` are captured mock stdout logs from `eval_mirbench_sotas.py` (`0.8875`/`0.9410`) and `eval_external_benchmarks.py` (`0.9102`/`0.8415`) (`eval_3.log` is a `ModuleNotFoundError: xgboost` traceback from `eval_isomir_cohort.py`). `GeoTarget-RNA-Probabilistic-Optimized/src/eval_final.py` and `GeoTarget-RNA-Top6/src/eval_final.py` are `0`-byte empty files (not mocks).

#### §2.4c Verified Non-Mock `time.sleep()` & `MagicMock` Utilities (Accounted Across Remaining `630/717` Authored `.py` Files)
- **API rate-limiting & HTTP backoff:** `Dataset/retrieve_sequences.py:91` (`time.sleep(2)`), `GeoTarget-RNA-{6D-Vital,Probabilistic,Probabilistic-Optimized}/scripts/prepare_external_data.py:{75,85,101,111}` (Ensembl REST rate-limiting), and `Experimentation_Distillation/models/DeepExoMir/deepexomir/data/download.py:161` (HTTP retry backoff).
- **SLURM/TensorBoard polling & watchdog:** `Experimentation_Distillation/models/DeepExoMir/scripts/{_monitor_and_chain,_run_multi_seed,monitor_to_file,monitor_v6,monitor_v8}.py` (process/log polling) and `ExternalBenchmarks/test_import_hang.py:8` (`15s` import-hang stack dump).
- **Library import shims & unit-test AST fixtures:** `ExternalBenchmarks/{eval_pipeline,eval_pipeline_old,eval_prob_pipeline,run_representation_ablation}.py` use `unittest.mock.MagicMock` solely to shim PyTorch 2.1.2 `danling`/`transformers` imports; `tests_e2e_unified/tests_self/test_tier2_ast_forensics.py:31-32` contains synthetic negative AST test fixtures.

---

## 3. Verified Model Architectures & Exact Active vs. Unused Parameter Table

All counts below were verified directly from `state_dict` / `nn.Module` inspection against `cleanroom_thesis_pipeline/run_tier2_ablation_and_multiseed.py:94-295`, `GeoTarget-RNA-reproduction-experiment/`, and `GeneExpression_Repression_Experiment/outputs/full_benchmark/benchmark_results.json:66`:

| Model Variant | Source / Checkpoint | Total `state_dict` Trainable Params | Aux / Unused Weights | Active Forward-Pass Inference Params |
|---|---|---|---|---|
| `v1_native_6d` | `04_retrained_models/student_baseline/best_student_baseline.pt` | `265,537` | `0` | **`265,537`** |
| `v1_teacher_22d` | `04_retrained_models/teacher/best_teacher.pt` | `266,561` | `0` | **`266,561`** |
| `v2_native_6d` | `v2_models/best_v2_student_native_6d.pt` | `1,783,471` | `7,710` (`aux_physics_head`) | **`1,775,761`** |
| `v3_lupi_6d` | `v3_models/best_v3_student_lupi_6d.pt` | `1,533,023` | `7,710` (`aux_physics_head`) | **`1,525,313`** |
| `v4_native_6d` | `v4_models/best_v4_student_native_6d.pt` | `2,064,367` | `7,710` (`aux_physics_head`) | **`2,056,657`** |
| `v5_native_6d` / `v5_lupi_6d` | `v5_models/best_v5_student_{native,lupi}_6d.pt` | `2,439,763` | `7,710` (`aux_physics_head`) | **`2,432,053`** |
| `v5_teacher_30d` | `v5_models/best_v5_teacher_30d.pt` | `2,442,835` | `7,710` (`aux_physics_head`) | **`2,435,125`** |
| `GeoTargetRNAv5_NoGraph` | `run_tier2_ablation_and_multiseed.py:94-231` | `2,141,907` | `7,710` (`aux_physics_head`) | **`2,134,197`** (`1,868,084` duplex + `266,113` phys/FiLM/head) |
| `GeoTargetRNAv5_DuplexOnly` | `run_tier2_ablation_and_multiseed.py:234-258` | `2,291,028` | `7,710` + `266,113` unused in `self.core` (`273,823` total) | **`2,017,205`** (`1,868,084` duplex + `149,121` head) |
| `GeoTargetRNAv5_NoPhysics` | `run_tier2_ablation_and_multiseed.py:261-294` | `2,522,836` | `7,710` + `266,113` unused in `self.duplex_core` (`273,823` total) | **`2,249,013`** (`166,272` graph + `1,868,084` duplex + `214,657` head) |
| `GeoTarget3UTRRepressionNet` | `GeneExpression_Repression_Experiment/.../geotarget_3utr_repression_seed42.pt` | `454,781` | `0` | **`454,781`** |

---

## 4. Dataset Provenance, Splits & Overlap Ledger

| Dataset / Split | Total Rows | Composition / Positives | Overlap vs. Corresponding Training Set | Verified Disjoint / Clean Subset |
|---|---|---|---|---|
| `v26_massive_genomic_dataset.csv` | `573,656` | `Manakov2022::train` + `Hejret2023::train`; `train=509,849` (`325,489` pos, $\pi=0.638403$), `val=56,650` (`36,157` pos, $\pi=0.638252$), `leftout=7,157` (`4,357` pos, $\pi=0.608775$) | Internal `leftout_indices.npy` (`N=7,157`) shares `88.51%` of rows (`6,335/7,157`) and `88.76%` of unique `gene_cluster_ID`s (`4,879/5,497`) with `train` (`89.07%` row-level [`6,375/7,157`] and `89.39%` unique-cluster [`4,914/5,497`] vs `train+val`); quarantined | `val_disjoint_mask.npy` = `18,583` cluster/target-disjoint val rows (`Val_Unseen_miRNA=28`, skipped by `>= 50` gate in `v5.py:535`) |
| `AGO2_eCLIP_Manakov2022_leftout` (`mirbench_v7`) | `20,054` | Balanced (`50.0%` pos), `328` unique miRNAs, `10,010` targets | `0 / 328` miRNA overlap (`0.00%`), `0` exact pair overlap, `1,220 / 20,054` (`6.08%`) 50-nt target overlap (`train_test_overlap_audit.json:13-28`) | **`18,834`** target- and pair-disjoint rows (`0` miRNA, `0` target, `0` pair overlap) |
| `AGO2_eCLIP_Klimentova2022_test` (`mirbench_v7`) | `954` | Balanced (`50.0%` pos), `113` unique miRNAs, `474` targets (`954` unique pairs) | `109 / 113` miRNAs (`99.16%` rows) seen in `v26` train; `104` target overlaps (`10.90%`); `16` exact pair overlaps (`1.68%`) (`train_test_overlap_audit.json:29-44`) | **`850`** target- and pair-disjoint rows (still `99.16%` seen-miRNA cross-lab test) |
| `ExternalBenchmarks/data/processed/klimentova_benchmark.parquet` | `954` | `940` unique pairs (`14` internal duplicates); matches `BiB_submission` split | `18` overlapping rows with `v26` train; intersects `mirbench_v7` Klimentova on **`505` shared pairs** (`477/477` pos, `28/477` neg) | Reconciled in `D11` (`DeepExoMir_v19`: `0.8679` on 940-uniq vs `0.8291` on `mirbench_v7`) |
| `ExternalBenchmarks/data/processed/{v26_leftout,encori,mirtarbase_{bal,imbal},zero_entity_*}.parquet` | `7,079` / `558` / `10k` / `55k` | Historical external evaluation parquets | `0` exact pair overlap with `v26` train | Note: `mirtarbase_supplement.parquet` (`477,084` rows) has `99.62%` positive base rate (`475,287` pos) |
| `Agarwal2015` $\to$ `McGeary2019` (Stage 2 Repression) | Train `265,180`; Test `54,920` | `Agarwal2015`: `4,035` 3' UTRs, `74` miRNAs; `McGeary2019`: `8,129` RefSeq IDs, `7` miRNAs (`40,020` TS-aligned, `7,516` canonical, `32,504` non-canonical) | `0 / 7` miRNA & `0 / 7` `7mer-m8` overlap, **but `3,136 / 8,129` `RefSeq_ID`s (`21,467` rows) + `215 / 8,128` UTRs (`1,472` rows) overlap (`21,474 / 54,920 = 39.10%`)**; internal val used `random_split(..., seed=42)` | Strictly UTR+RefSeq-disjoint `McGeary2019`: **`33,446`** Full, **`24,246`** TS-aligned, **`5,054`** Canonical, **`19,192`** Non-Canonical (`M3` uses 2D block-disjoint `Agarwal2015` val) |

---

## 5. Chronological SLURM & Experimental Output Lineage

| Date (2026) | SLURM Job / Phase | Primary Log / Artifact Path | Key Verified Empirical Outcome |
|---|---|---|---|
| Jul 20 | `7323075` (Leaky random split) | `GeoTarget-RNA/logs/geotarget_7323075.out` | `Test AUC = 1.0000, APS = 1.0000` (flagged & rejected due to entity leakage) |
| Jul 20 | `7323679` (Fixed Phase-1 GNN) | `GeoTarget-RNA/logs/geotarget_7323679.out` | `Test AUC = 0.8011, APS = 0.8645` on `leftout_indices.npy` (`88.51%` cluster overlap) |
| Jul–Aug | `7381387`, `7738557` (Retrain & LUPI) | `GeoTarget-RNA-Retrain/logs/train_teacher_7381387.out`, `GeoTarget-RNA-LUPI/logs/train_lupi_7738557.out` | Teacher `Test AUC=0.7871, APS=0.8770`; LUPI `Val AUC=0.7855, APS=0.8764`, `leftout APS=0.8610` |
| Aug 17–19 | `7520599` vs `7538936` (2D vs 3D Pilot) | `GeoTarget-RNA-3D/logs/train_2d_7520599.out`, `train_3d_7538936.out` | 2D ViennaRNA `Val APS = 0.5674` peak (`0.5572` ep5) vs 3D RhoFold `0.5017` peak (`0.4958` ep5) |
| Sep 20 | `7917202` (miRTarBase Supplement) | `logs/eval_pipeline_apptainer_7917202.out` | Exposed `99.62%` positive base rate (`475,287/477,084`): `APS = 0.9977` at `AUROC = 0.5857` |
| Sep 25 | `7961352` (RiNALMo LoRA) | `logs/lora_train_7961352.out` | Internal `Val AUROC = 0.9836`, collapsed externally to `0.6979` (Klimentova) / `0.7397` (Manakov) |
| Oct 10–12 | `8107038`..`8130660` (Cleanroom Path B `v1`) | `GeoTarget-RNA-reproduction-experiment/08_reports/provenance_recovery_audit.md`, `07_logs/slurm_retrain_8120656.out` | Closed Path A (`cos=0.8424`, $\Delta_{\max}=6.2379$); retrained clean `v1` (`Manakov APS = 0.8351`, `AUROC = 0.7920`) |
| Oct–Nov | `v2` $\to$ `v5` Progression | `scratch/slurm_train_v5.out`, `cleanroom_thesis_pipeline/outputs/slurm_cleanroom.out` | `v2` (`0.8642`) $\to$ `v3` (`0.8662`) $\to$ `v4` (`0.8697`) $\to$ `v5 LUPI` (`0.8706`, ECE `2.40%`), `Uniform 1/6 Ens` (`0.8707`); sealed gate PASS |
| Nov 19 | Tier 2 Ablations & Multi-Seed (23 ckpts) | `cleanroom_thesis_pipeline/outputs/tier2_ablation_multiseed/slurm_tier2_final.out`, `tier2_ablation_and_multiseed_metrics.json` | `NoGraph` 5-seed ens `0.8714` Manakov APS (`TOST p=0.0015` vs `miRBind2`), `DuplexOnly` `0.8692`, `NoPhysics` `0.8685` |
| Nov 27 | `8420078_[0-15]` + `8420079` (3' UTR Repression) | `GeneExpression_Repression_Experiment/logs/gt_utr_final_8420079.out`, `outputs/full_benchmark/benchmark_results.json` | `GeoTarget-3UTR` 3-seed ens: `r=0.3103` (`N=54,920`), `r=0.3088` vs `TargetScan 8.0 Weighted Context++` `r=0.2986` (`N=40,020`, Williams `p=0.0059`) |
