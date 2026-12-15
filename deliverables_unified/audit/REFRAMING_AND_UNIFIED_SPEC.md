# Reframing & Unified Engineering Specification (`F4`)

**Audit Date:** 2026-12-01  
**Selected Framing:** **Option A — Two-Stage Sequence-Only Dual-Geometry Duplex Modeling & Biophysical Distillation (`GeoTarget-NoGraph` + `GeoTarget-3UTR`)**  
**Verification Alignment:** `TEST_INFRA.md` §3.1–3.4, `tests_e2e_unified/` (`T1.1`–`T4.2`), and `ORIGINAL_REQUEST.md` (`R1`–`R3`).

---

## 1. Locked Scientific Goal, Title & Model Naming (Option A)

### 1.1 Empirically Defensible Scientific Goal & Title
- **Locked Working Title:** *Sequence-Only Dual-Geometry Duplex Modeling and Biophysical Distillation for AGO2 Binding and 3' UTR Repression*
- **Core Scientific Thesis:**
  1. **2D Pairwise Duplex Geometry Drives Site-Level AGO2 Binding:** Across `v1` $\to$ `v5` and the 23-checkpoint Tier 2 retrained ablations, replacing 50-nt intramolecular target graphs and DNA-vocabulary `NT-2.5B` token features (`<unk>` fragmentation on uracil) with lossless Dual-Geometry 2D pairwise tensors (Skewed Antiparallel Locus $k=i+j$ `[B,22,75,26]` + Cartesian `[B,19,50,26]`) drives a `+0.0355` APS lift (`0.8351` $\to$ `0.8706`, `+0.0900` on non-canonical sites) on `Manakov2022_leftout` (`N=20,054`).
  2. **Graph & Foundation-Model Removal Without Accuracy Loss:** Structurally removing the `NT-2.5B` `TransformerConv` branch yields **`GeoTarget-NoGraph`** (`NoGraph`, `2,134,197` active inference / `2,141,907` total trainable parameters, 100% MIT-licensable, zero genomic conservation tracks, zero synthetic RBP noise), achieving `0.8713` APS (Seed 42) and `0.8714` 5-seed ensemble APS—statistically equivalent within $\pm 0.01$ APS (`TOST p = 0.0015`) to external state-of-the-art `miRBind2` (`0.8701`), while 6D biophysical FiLM + Tri-Level LUPI distillation yields `+0.0021` APS over `Pure 2D DuplexOnly` (`0.8692`, `p = 0.0005`) and reduces calibration ECE from `9.99%` to `2.14%` on Seed 42 and from `9.92%` to `2.33%` on the 5-seed ensemble (compared to `9.91%` to `2.40%` on Full v5 LUPI 6D, with analytical Bayes prior-shift adjustment).
  3. **Bridging Physical AGO2 Occupancy to 3' UTR Repression:** Zero-shot site-binding scores (`GeoTarget-NoGraph` max-site $r = 0.2215$) trail canonical seed counting ($r = 0.2601$) on gene-level $\log_2\text{FC}$ (`McGeary2019`, `N=54,920`), whereas aggregating frozen Stage 1 `encode_duplex` 256D representations across 50-nt sliding windows (`stride = 25` nt, `max = 2,000` nt) via **`GeoTarget-3UTR`** (`GeoTarget3UTRRepressionNet`, `454,781` trainable parameters trained on `Agarwal2015`) reaches $r = 0.3103$ (`N=54,920`) and $r = 0.3088$ vs. `TargetScan 8.0 Weighted Context++` ($r = 0.2986$, `N=40,020`, Williams $p = 0.0059$)—re-verified in M3 under a strict 2D block-disjoint `Agarwal2015` split and a `33,446`-row strictly RefSeq+UTR-disjoint `McGeary2019` subset.

### 1.2 Locked Model Names & Candid Scope Boundaries
- **Stage 1 Primary Architecture:** `GeoTarget-NoGraph` (schema key `NoGraph`; `GeoTargetRNAv5_NoGraph`).
- **Stage 2 Primary Architecture:** `GeoTarget-3UTR` (schema key `GeoTarget_3UTR`; `GeoTarget3UTRRepressionNet`).
- **Candid Scope Boundaries (Mandatory in Paper & Thesis Limitations):**
  - *Cross-lab seen-miRNA shift (`Klimentova2022_test`, `N=954`, `99.16%` seen miRNAs):* `v26`-trained `GeoTarget-NoGraph` (`~0.852` APS) trails `miRBind2` (`0.8905` APS), reflecting upstream training corpus scale (`325,489` `v26` positives vs. `~1.25M` debiased `miRBench` positives) rather than architectural capacity.
  - *Canonical-site transcripts (`McGeary2019`, `N=7,516`):* `TargetScan 8.0 Weighted Context++` (which incorporates 100-vertebrate conservation $P_{\text{CT}}$ and 3P-seq isoform abundance) leads on canonical-site-only subsets ($r = 0.3482$ vs. `GeoTarget-3UTR` $r = 0.3164$), while `GeoTarget-3UTR` leads on the full (`N=54,920`) and TS-aligned (`N=40,020`) cohorts without conservation or isoform tracks.
  - *Zero-shot site-to-repression gap:* Physical AGO2 binding likelihood alone does not predict mRNA fold-change without UTR-level aggregation (`GeoTarget-3UTR`).
  - *No unverified claims:* Zero claims of active `NT-2.5B` or `RNA-FM` usage, zero PhyloP conservation usage (`p22[:, 15:17] = 0.0`), zero synthetic RBP channels (`p22[:, 20:22]` excluded), and zero active `28`-row unseen-miRNA val gate claims.

---

## 2. M2 Engineering & Evaluation Spec (`unified_cleanroom/` Stage 1)

### 2.1 Package Layout & Required Output Artifacts (`unified_cleanroom/outputs/stage1/`)
Conform strictly to `TEST_INFRA.md` §3.2:
- `unified_cleanroom/` modules: `__init__.py`, `verify_unified_pipeline.py`, `data/`, `models/`, `train/`, `eval/`.
- `stage1_metrics.json`: MUST use a top-level `"cohorts": {...}` wrapper (`cohorts` $\to$ cohort key $\to$ model $\to$ `{aps, auroc, brier, ece, optional mcc, raw_brier, raw_ece}`), placing any metadata or non-cohort summary dicts outside `"cohorts"`; every cohort key inside `"cohorts"` MUST match `df["dataset"]`, `<dataset>_full`, or `<dataset>_target_disjoint` (`is_target_disjoint_from_train == True`), keeping non-canonical/seen-miRNA strata in `stage1_error_analysis.json`. Use 10-bin ECE and dynamically computed `PI_TRAIN` / `BAYES_LOG_SHIFT = logit(PI_TRAIN) - logit(PI_TEST)` from actual training labels (remediating `D9`).
- `stage1_bootstrap.json`: Must contain `bootstrap` (`B >= 2000` paired miRNA- and target-clustered resamples), `tost` (equivalence margin $\pm 0.01$ APS), and `holm` (Holm-Bonferroni FWER adjustment).
- `stage1_predictions.parquet`: Columns `dataset`, `miRNA`, `target`, `label`, `is_target_disjoint_from_train`, `seed_type`, plus `prob_<model>` (and optional `raw_prob_<model>`). Zero `NaN`/`Inf`; all probabilities in `[0.0, 1.0]`.
- `stage1_error_analysis.json`: Must contain both **seed-stratum breakdown** (`1_8mer`, `2_7mer_m8`, `3_7mer_A1`, `4_6mer`, `5_Non_Canonical`) and **Klimentova seen-miRNA breakdown** (`klimentova` + `seen`/`mirna` error analysis).
- `stage1_split_manifest.json`: Disjoint `train_indices` / `val_indices`, `train_mirnas`, `train_targets`, `train_gene_clusters`, `val_disjoint_gene_clusters`, `train_seeds`, `val_disjoint_seeds` (when using external `*_path` fields, `*_indices_path` MUST point to `.npy` files loaded via `np.load`, whereas `train_mirnas_path`, `train_targets_path`, `train_gene_clusters_path`, `val_disjoint_gene_clusters_path`, `train_seeds_path`, and `val_disjoint_seeds_path` MUST point to `.json` list files loaded via `json.loads`, with `val_disjoint_*` non-empty). Must enforce **0 canonical miRNA overlap** on `Manakov2022_leftout`, **0 `gene_cluster_ID` & `seed` overlap** on internal `val_disjoint`, and exact row-level `is_target_disjoint_from_train` (`T2.2`).
- **SHA-256 Checkpoint Manifest (`checkpoints/manifest.json` or `stage1_manifest.json`):** Must cover every on-disk checkpoint under `outputs/stage1/checkpoints/` (with **zero unmanifested `.pt`/`.ckpt` files** on disk under `--strict` `T1.4`) and contain **`>= 2` distinct verified Stage 1 seed checkpoints** matching SHA-256.

### 2.2 Required Stage 1 Models, Ablations & Offline Baselines
- **Primary & Ablation Keys (`stage1_metrics.json` & `stage1_predictions.parquet`):**
  1. `NoGraph` (`GeoTarget-NoGraph`, multi-seed LUPI & Native)
  2. `DuplexOnly` (`GeoTargetRNAv5_DuplexOnly`)
  3. `NoPhysics` (`GeoTargetRNAv5_NoPhysics` or graph+duplex ablation)
  4. `FixedTeacher30D` (30D teacher with corrected `extra_8d` `[8:12]`/`[12:17]` central/supplementary slicing per `D5` and excluded/zeroed `p22[:, 20:22]` per `D1`)
  5. Optional reference comparisons: `Full_v5`, `StrategyA_v1`
- **Required Offline Domain & Literature Baseline Keys:**
  1. `CanonicalSeed` (Bartel `8mer` > `7mer-m8` > `7mer-A1` > `6mer` > non-canonical hierarchy)
  2. `ViennaRNA_RNAduplex` (thermodynamic $\Delta G_{\text{duplex}}$ via `RNA 2.7.2`)
  3. `Physics6D` (XGBoost and/or MLP over the 6D sequence-only biophysical vector)
  4. `miRBind2` (local checkpoint `GeneExpression_Repression_Experiment/external/miRBind_2.0/models/pairwise_onehot_model_20260105_200141.pt`)
  5. `miRBenchCNN` (local checkpoint `~/.miRBench/models/20612339/miRBenchCNN_Manakov/miRBenchCNN_Manakov_v7.keras`)
  6. `DeepExoMir_v19` (local checkpoints under `Experimentation_Distillation/models/DeepExoMir/checkpoints/`, evaluated on standardized `mirbench_v7` with `D11` split reconciliation vs `klimentova_benchmark.parquet` noted).
  - *Offline Availability Note:* 7 additional `miRBench` predictors (`TargetNet`, `TargetScanCNN`, `InteractionAwareModel`, `miRNA_CNN_Hejret2023`, `CnnMirTarget`, `miRBind_Klimentova2022`, `miRBenchCNN_HejretCorrected`) lack cached weights in `~/.miRBench/models/20612339/` and cannot run offline without Zenodo download.

---

## 3. M3 Engineering & Evaluation Spec (`unified_cleanroom/` Stage 2 & Gates)

### 3.1 Strict 2D Block-Disjoint `Agarwal2015` Split & `McGeary2019` Cohorts
To remediate `D4` and satisfy `tests_e2e_unified` `T2.2`:
- **2D Block-Disjoint `Agarwal2015` Internal Train/Val Split:** Partition BOTH `utr3` (and version-stripped `RefSeq_ID`) into disjoint train/val UTR groups AND `miRNA` (canonicalized ID and `7mer-m8` seed `[1:8]`) into disjoint train/val miRNA groups; retain only `(train_utr, train_mir)` for training and `(val_utr, val_mir)` for validation, dropping off-diagonal cross-pairs. Assert **0 overlap** across ALL 4 axes (`miRNA`, `7mer-m8` seed, version-stripped `RefSeq_ID`, normalized `utr3`/`UTR_sequence`) between internal `Agarwal2015` train and val, AND **0 `miRNA` and `7mer-m8` overlap** vs `McGeary2019` test (providing explicit `agarwal_train_seeds`/`agarwal_val_seeds` in `stage2_split_manifest.json` and `mirna_seed` in `stage2_predictions.parquet` whenever `miRNA` uses miRBase IDs).
- **Required `McGeary2019` Evaluation Cohorts (`N = 54,920` total):**
  1. `full`: `N = 54,920`
  2. `ts_aligned`: `N = 40,020` (unambiguously aligned to `TargetScan 8.0`)
  3. `canonical`: `N = 7,516` (canonical TargetScan site transcripts)
  4. `non_canonical`: `N = 32,504` (`ts_aligned` rows without canonical TargetScan sites)
  5. `utr_disjoint`: **`N = 33,446`** strictly RefSeq- and 3' UTR-sequence-disjoint rows (`24,246` TS-aligned, `5,054` Canonical, `19,192` Non-Canonical), removing all `21,474` (`39.10%`) rows whose `RefSeq_ID` or `UTR_sequence` appeared in `Agarwal2015`.

### 3.2 Stage 2 Outputs, Model Keys, `TargetScan` NaN Rules & Statistical Tests (`TEST_INFRA.md` §3.3)
- **Required Model/Baseline Keys (`stage2_metrics.json` & `stage2_predictions.parquet`):**
  - `GeoTarget_3UTR` (matches `geotarget`; multi-seed + 3-seed ensemble over frozen M2 `GeoTarget-NoGraph` encoders)
  - `TargetScan_Weighted_ContextPP` / `TargetScan_ContextPP` (matches `targetscan`)
  - `miRBind2_3UTR` (matches `mirbind`; official V4 checkpoint `gene_level_model_20260113_164412.pt`)
  - `CanonicalSeed` (matches `canonical`; weighted canonical seed count)
  - Zero-shot site-scoring tracks: `ZeroShot_GeoTarget_NoGraph`, `ZeroShot_DuplexOnly`, `ZeroShot_miRBind2_SiteCNN`
- **Stage 2 Output Files (`unified_cleanroom/outputs/stage2/`):**
  - `stage2_metrics.json`: MUST use a top-level `"cohorts": {...}` wrapper (`cohorts` $\to$ cohort $\to$ model $\to$ `{pearson_r, spearman_rho, r2, rmse, mae, binary_repression_auroc, binary_repression_ap, n_samples}`; binary repression defined as `log2fc < -0.05` scored by `-y_pred`), placing `williams` (`williams1959regression`, `steiger1980tests`), `delong` (`delong1988comparing`), and summary metadata **OUTSIDE `"cohorts"` at top level** (never inside `"cohorts"` or `"cohorts.full"`). **Never emit `null`/`None` (or CSV `NaN`) for `r2`, `rmse`, or `mae` on `ZeroShot_*` tracks** across `stage2_metrics.json`, `stage2_utr_disjoint.json`, or `stage2_per_mirna.{json,csv}` (omit uncomputed regression keys in JSON rather than writing `null`; only `binary_repression_auroc`/`binary_repression_ap` may be `null` on single-class subsets).
  - **`TargetScan` `NaN` & `full` Cohort Contract (`T2.3`):** `log2fc` and all learned/full-coverage columns must be 100% finite across all `54,920` rows; `TargetScan*` columns must be 100% finite on `is_ts_aligned == True` rows and may contain `NaN` only on `~is_ts_aligned` unaligned rows (zero `Inf`). In `stage2_metrics.json`, `cohorts.full` MUST either omit `TargetScan*` or set `{"excluded": true}` with no numeric metrics; `TargetScan*` is evaluated strictly on `is_ts_aligned == True` rows in `ts_aligned`, `canonical`, `non_canonical`, `utr_disjoint`, and `stage2_per_mirna`.
  - `stage2_per_mirna.json` / `stage2_per_mirna.csv`: If `stage2_per_mirna.json` exists (`T2.3` prefers `.json` over `.csv`), it MUST map exact `df["miRNA"]` strings directly at top level (`{miRNA: {model: {...}}}`) with **no wrapper key** and no metadata dicts. Canonical CSV columns: `miRNA,model,pearson_r,spearman_rho,r2,rmse,mae,binary_repression_auroc,binary_repression_ap,n_samples` (avoid `NaN` cells for `ZeroShot_*` by computing or omitting `NaN`-producing tracks in JSON).
  - `stage2_utr_disjoint.json`: MUST use a top-level `"models": {...}` wrapper for strictly RefSeq- & 3' UTR-disjoint McGeary evaluation metrics alongside top-level `"refseq_overlap": 0` and `"utr_overlap": 0` assertions (and no `null` `r2`/`rmse`/`mae` values).
  - `stage2_predictions.parquet`: Columns `miRNA`, `RefSeq_ID`, `UTR_sequence`, `log2fc`, `is_ts_aligned`, `is_canonical`, `is_non_canonical`, `is_utr_disjoint`, plus `mirna_seed` (recommended when `miRNA` uses miRBase IDs) and model prediction columns matching `stage2_metrics.json`.
  - `stage2_split_manifest.json` + Checkpoint SHA-256 manifest (`checkpoints/manifest.json` or `stage2_manifest.json`): `stage2_split_manifest.json` MUST include all **6 required `T2.2` keys** (inline JSON list or `*_path` `.json` list): `agarwal_train_mirnas`, `agarwal_val_mirnas`, `agarwal_train_refseqs`, `agarwal_val_refseqs`, `agarwal_train_utrs`, `agarwal_val_utrs`, plus `agarwal_train_seeds` and `agarwal_val_seeds` whenever `miRNA` uses miRBase IDs. `outputs/stage2/checkpoints/` MUST contain `>= 1` verified Stage 2 checkpoint matching SHA-256 and **zero unmanifested `.pt`/`.ckpt` files** on disk (`--strict` `T1.4`).
- **Unified Programmatic Gate & Legacy Preservation (`M3`):**
  - Implement `unified_cleanroom/verify_unified_pipeline.py` (`EXIT 0`, verifying SHA-256 manifests, zero-leakage assertions, `<1e-5` metric recomputation, and zero hardcoded metrics).
  - Sealed pillars (`cleanroom_thesis_pipeline/`, `thesis_handoff_bundle/`, `GeneExpression_Repression_Experiment/`, `tests_e2e_unified/`) MUST remain unmodified and `verify_cleanroom.py` + `verify_benchmark_gate.py --bundle-only` MUST remain `EXIT 0`.

---

## 4. Mandatory Coding, AST, Provenance, LaTeX & SLURM Rules

### 4.1 `T2.1` AST & Static Forensics Constraints (`unified_cleanroom/**/*.py`)
1. **Zero Sleep Calls:** Never import/call `time.sleep` (or aliased `sleep`) anywhere under `unified_cleanroom/`.
2. **Zero Label-Conditioned RNG:** Never condition random generation or `np.where` on `label`/`y` values (`len(y)`, `y.shape`, `if y is not None:` for shuffling/bootstrapping are allowed). Always split RNG index generation and label indexing into separate statements (`idx = rng.integers(0, len(y), size=len(y)); y_boot = y[idx]`, never `y[rng.integers(...)]` in one `Assign` statement, which `T2.1` flags).
3. **Zero Hardcoded Metric Dicts or Legacy Fake Literals:** Never construct dict/`dict()`/subscript assignments containing `>= 2` metric keys with constant numeric values (except `0.0` accumulators and `METRIC_TOLS`), and never reference banned legacy fake literals (`0.9485`, `0.8458`, `0.7672`, etc.).
4. **Zero Synthetic RBP Noise (`p22[:, 20:22]`):** Never write RNG, tainted variables, or non-zero constants to `[:, 20:22]`, `[:, 20:]`, `[:, 20]`, or `[:, 21]` — and **never include `"rand"` inside any variable name** (e.g., avoid `strand_vec`) assigned into columns `20:22`. Zero-fill `p22[:, 20:22] = 0.0` or omit synthetic columns entirely.
5. **Normalize RNA Before `[8:12]` / `[12:17]` Slicing:** Always normalize sequences **first** (`m_norm = m_raw.upper().replace("T", "U")`) and **then** slice `m_norm[8:12]` / `m_norm[12:17]` before calling `rev_comp(...)`, matching `T2.1`'s AST slice extractor. Note that any helper function with `"pairing"` in its name that calls `rev_comp` triggers `T2.1`'s dual `[8:12]` + `[12:17]` check unless scoped with `cent`/`central` or `supp`/`supplementary`/`rescue`.
6. **Zero Dead Validation Gates:** Never include `>= 50` or `> 49` sample-count bypasses on validation strata.

### 4.2 `T3.1–T3.3` & `T4.2` Deliverable, Provenance & Quarantine Rules (`M4–M6`)
1. **Zero Corrupted Tab Escapes (`T3.1`):** Always use Python raw strings `r"..."` or escaped `"\\text{"` when generating `.tex` or `.md`; never emit `<TAB>ext{`, `<TAB>heta`, `<TAB>imes`, or `<TAB>au`.
2. **Non-Results Table Captions (`T3.3`):** Every non-empirical LaTeX table (hyperparameters, architecture, notation, config, discrepancy/quarantine, literature inventory) MUST declare its role in `\caption{...}` (placed above or below `tabular`).
3. **Strict Provenance (`T3.3` & `T4.2`):** Every numeric claim in `EVIDENCE_PROVENANCE_MATRIX.csv` MUST resolve within `<= max(1e-5, 0.5 * 10**(-dp))` against raw `.json`/`.csv`/`.tsv`/`.parquet` files under `unified_cleanroom/outputs/`, `cleanroom_thesis_pipeline/outputs/`, or `GeneExpression_Repression_Experiment/outputs/`, and **MUST NEVER** cite `COAUTHOR_REVIEW_SUMMARY.md`, `REPOSITORY_MASTER_INDEX_AND_ARGON_AUDIT.md`, or `THE_COMPLETE_STORY_OF_GEOTARGET_RNA.md`.
4. **Legacy-Myth Quarantine (`T3.2`):** Enforce the `DISCREPANCY_LEDGER.md` §2 quarantine list across `deliverables_unified/{blueprint,paper,thesis,tables}/`.

### 4.3 Mandatory SLURM Job-Naming Constraint
- **NEVER include the word `video` in any SLURM job name (`--job-name` / `#SBATCH -J`) under any circumstances.**
