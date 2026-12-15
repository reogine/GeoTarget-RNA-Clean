# Point-by-Point Response to External Peer Review (`GeoTarget-RNA`, Rounds 1–4)

**Manuscript:** *GeoTarget-RNA: Dissecting Sequence, Structural, Foundation-Model, and Biophysical Inductive Biases from AGO2 Duplex Binding to Full-Length 3' UTR Repression*  
**Table Numbering Convention (Synchronized with Compiled `paper/main.pdf`):**
- **Table 1** (`tab:arch_hyperparams`): Architecture, channel specs, hyperparameters, & dual licensing
- **Table 2** (`tab:evolution_v1_v5`): Generational evolution (`v1` $\to$ `v5`) & Phase I pilots
- **Table 3** (`tab:branch_ablations`): Controlled & retrained branch ablations + multi-seed ensembles
- **Table 4** (`tab:stage1_cleanroom`): Strict 2D block-disjoint `v26` clean-room Stage 1 benchmark
- **Table 5** (`tab:seed_strata`): Bartel seed-stratum progression (`v1` $\to$ `v5` $\to$ `v26` $\to$ 2.17M `miRBench`)
- **Table 6** (`tab:stage1_bootstrap`): Complete Stage 1 Holm-Bonferroni (`family` & `joint m=23`) + full dual `±0.5% / ±1.0%` TOST
- **Table 7 (Panels A & B)** (`tab:mirbench_4set`): Complete balanced `miRBench v7` (2.17M, Panel A) & complete balanced `miRBench v5` vs. `DeepExoMir` (Panel B)
- **Table 8** (`tab:stage2_main`): Stage 2 full-UTR silencing, UTR-disjoint, 3-way seed strata, & verified `scanMiR 1.12.0`
- **Table 9** (`tab:stage2_per_mirna`): Stage 2 per-miRNA breakdown & Webb 6-point restricted wild cluster bootstrap (`B = 9,999`)
- **Table 10 (Parts A–E)** (`tab:stage2_controls`): 9-variant ablations (A), 3kb coverage (B), Zero-Seed OLS shrinkage (C), HEK293FT `GSE140218` + TargetScan 8.0 (D), & exact Stage-2 wall-clock latency (E)

**Revision Summary:** Every quantitative claim traces programmatically to verified raw JSON/Parquet artifacts on disk via `deliverables_unified/build_deliverables.py` and `deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv`. Below we first detail our **Round-4 Surgical Forensic Resolutions** (addressing all five actions to acceptance plus direct source-code verifications), followed by the consolidated **Round 2–3** and **Round 1** records.

---

## Round 4 Surgical Forensic Audit Resolutions (Five Actions to Acceptance)

### R4-1. Target-Only Zero-miRNA Sanity Check on `v26` / `unified_cleanroom` & Stage-2 Weight Provenance
- **Critique:** Because `v26` restricted 100% of negatives (`207,653`) to `three_prime_utr`-containing annotations while positives retained `intron`/`exon`/`five_prime_utr` annotations, Sammut's miRNA-only Decision Tree is structurally blind to a target-side compositional shortcut. Quantify the target-only shortcut directly, document it candidly, and state explicitly whether Stage 2 freezes `v26` or `v7` Stage-1 weights.
- **Resolution (`peer_review_revisions/outputs/r4_v26_shortcut_and_stage1_tost.json`; Paper Sections 2.1, 2.4, 4):**
  1. **Exact Region Confound Audit (`v26` full `573,656` rows):** Confirmed `207,653/207,653` (`100.00%`) negatives carry `three_prime_utr`-containing annotations, whereas **`216,734/366,003` (`59.22%`) positives** come from non-3'UTR annotations (`intron 94,735`, `exon 69,124`, `five_prime_utr 20,089`, `NA 18,990`, multi-region `13,796`; `unified_cleanroom` train `172,642/290,825 = 59.36%`). A region-label oracle alone achieves **`AUROC = 0.7961, APS = 0.8524`**.
  2. **Zero-miRNA 346D Target-Only Classifier (`HistGradientBoosting` on nucleotide/1–4mer/AU/GC/homopolymer target features):**
     - Trained on `v26` clean-room: `v26_cleanroom_val_all` **`AUROC = 0.5615, APS = 0.6998`** (vs. `0.6539` val base rate; `LogisticRegression` `0.5365 / 0.6827`), **collapsing to `AUROC = 0.4889` on 3'UTR-only validation rows** and dropping to **`AUROC = 0.5073` on blind `Manakov2022_leftout`**.
     - Size-matched region-unconfounded `miRBench v7` (`455,544` rows): target-only `v7_val` **`AUROC = 0.4320` (`APS = 0.4528`)**, blind `Manakov2022_leftout` `0.5090`.
     - **Interpretation:** Confirms a real but moderate target-region compositional shortcut on `v26` that does not inflate blind `miRBench` test metrics and is eliminated by our 2.17M `miRBench v7` retraining.
  3. **Explicit Stage-2 Weight Provenance:** Explicitly stated in Sections 2.1, 2.4, 4, and Table 1 that Stage 2 freezes **`v26` clean-room Stage-1 weights** (`nograph_student_lupi_6d_seed42.pt` + `duplex_only_seed42.pt`), noting re-freezing atop 2.17M `miRBench v7` weights as immediate future work.

---

### R4-2. Resolving Stage 2 `6D RNAduplexfold` vs. `concat RNAfold` Contradiction (Table 10E & Section 2.4)
- **Critique:** Clarify exactly which ViennaRNA calls `Stage2WindowEncoder` executes per window (and whether 6D FiLM is stubbed/zeroed), flag pair-specific `concat RNAfold` as non-amortizable, and compare single-threaded `miRBind2-3UTR V4` fairly against both 1-thread and 48-thread `GeoTarget`.
- **Direct Code Verification (`unified_cleanroom/models/geotarget_stage2.py:110–145`, `stage2_dataset.py:125–257`):**
  - `Stage2WindowEncoder` calls **pre-FiLM `self.nograph.encode_duplex(t_tok, m_tok, stem_mask)`** (256D) and `self.duplex(t_tok, m_tok, stem_mask)`. It executes **ZERO 6D `RNAduplexfold`** (bypassing `226.88–639.00 ms/UTR`) and **ZERO stubbed FiLM inputs**.
  - However, its window `stem_mask` invokes pair-specific **non-amortizable `concat RNAfold(win_50 + miRNA)`** (`4.17–4.38 ms/win`, **`165.46 / 328.95 / 515.62 ms/UTR`** across 1/2/3 kb — `919–2,864 CPU-h` per 20M genome-wide pairs).
  - **Resolution (Table 1, Table 10E, Sections 2.4, 3.3, 4):** Replaced Table 10E columns to show exact **`Concat Fold*` (non-amortizable)**, **`Tgt. Fold (Ref.)†`** (explicitly labeled an amortizable reference not currently invoked by Stage 2), **`GT NN (48t)`**, **`GT Total (1t)`** (`1,449.02 / 2,936.35 / 4,408.71 ms/UTR`), and **`MB2 V4 (1t)`** (`75.24 / 76.76 / 114.84 ms/UTR`, noting `miRBind2-3UTR V4` is effectively single-threaded at `75.09–114.71 ms` on 48 threads).

---

### R4-3. Recalibrating Prose Claims, Complete Joint `m=23` Holm / `±0.5%` TOST, & Exact WCR Equation
1. **Elevating `MB-DuplexOnly` & Complete Stage-1 Table 6 (`r4_v26_shortcut_and_stage1_tost.json`, Tables 6 & 7A, Abstract, Sections 3.2 & 4):**
   - Elevated FiLM-free **`MB-DuplexOnly` (`2.02M` params, `23.54 ms/pair`)** as our primary scalable Stage-1 architecture alongside `MB-NoGraph`: on `miRBench v7` Seed 42, `MB-DuplexOnly` scores **`0.8776` Manakov LO, `0.8880` Klimentova (`+0.0061` over `MB-NoGraph S42`), `0.8788` Manakov Test (`0.8763` Disj.), `0.8800` Hejret** (`0.8816` 4-set Macro APS vs. `0.8802` `MB-NoGraph S42`), while eliminating 6D `RNAduplexfold` overhead. Framed 6D FiLM + Tri-Level LUPI candidly as a small-corpus regularizer redundant at 2.17M scale.
   - **Populated all 11 previously missing `±0.5%` TOST cells in Table 6** and explicitly retracted tight `±0.5%` equivalence for `v26 NoGraph (5S)` vs. `miRBind2` (**`p = 0.3048`**, passing `±1.0%` only at `p = 0.0005`).
   - Added **joint `m=23` Holm-Bonferroni** across all 23 Table 6 comparisons: `MB-NoGraph 4S`, `MB-NoGraph S42`, and `MB-DuplexOnly` vs. `v7`-retrained `miRBind2`—and `MB-NoGraph 4S` vs. `v5` `miRBind2`—ALL survive joint `m=23` Holm at **`p_Holm,m=23 = 0.0115`**.
   - Candidly credited 1D RNA-LM models where they lead (`DeepExoMir-Lite` leads balanced `miRBench v5` Macro APS at `0.8631`; `DuplexFM` reports `0.889` on CLASH `Hejret`).
2. **Hybrid Pretrained-Embedding + 10D/4D Biophysical Framing for Stage 2 (Abstract, Sections 2.4, 3.3, 4):**
   - Described `GeoTarget-RNA-3UTR` explicitly as a **hybrid pretrained-embedding + 10D/4D biophysical architecture**: `No_10D_Aux` (`0.3038 / 0.2897`) confirms the Pearson-$r$ edge over raw-sequence `miRBind2-3UTR V4` originates from the 10D+4D biophysical channels, while `Random_Stage1_Weights` (`0.2853 / 0.2710`) confirms Stage-1 pretraining drives `+0.0257 / +0.0270` Pearson $r$ and superior $R^2$ calibration.
3. **Restricting Stage-2 Significance Claims & Exact WCR Formula (Table 9, Abstract, Sections 2.4, 3.3):**
   - Restricted statistically significant Stage-2 gains over `miRBind2-3UTR V4` strictly to **HeLa Spearman $\rho$ (`p_WCR = 0.0110` Full / `0.0092` Disjoint)** and **UTR-Disjoint $R^2$ (`p_WCR = 0.0319`)**; explicitly reported **Pearson-$r$ statistical parity at $G=7$** (`p_WCR = 0.5872` Full / `0.2521` Disjoint; effective cluster count $G^*\approx 2.04$) and non-significant HEK293FT WCR margins (`p_WCR = 0.2740` 4-Axis $r$, `0.0733` All-12 $R^2$).
   - Published our exact verified uncentered null-restricted score formula $z_i = \Delta\hat{\theta} + (\psi_{a,i}-\psi_{b,i})$ (`run_stage2_round3_diagnostics.py:95–96, 136`), noted the fixed-rank Hoeffding linearization caveat for $\rho$, added HEK293FT 4-Axis Disjoint WCR rows to Table 9, and cited **Kline & Santos (2012)** (`kline2012score`) and **Webb (2023)** (`webb2023reworking`).
4. **Source-Verified Defense of `BioGeMT/miRBind_2.0` Parameter Count (`147,249` vs. `147,241`):**
   - Direct inspection of official `BioGeMT/miRBind_2.0` (`code/pairwise_cnn_conservation/models.py:16`) confirms `self.pair_linear = nn.Linear(num_pairs, embedding_dim)` (`18 × 8 + 8 = 152` params including 8 bias terms, NOT bias-free `nn.Embedding(18,8)`'s `144`), proving our **`147,249`** count matches official `BioGeMT` bit-for-bit.

---

### R4-4. Completing `scanMiR` Fairness Context & Adding Official TargetScan 8.0 to HEK293FT (Tables 8, 9, 10D)
- **Resolution (`peer_review_revisions/outputs/r4_hek293_ts8_and_scanmir.json`; Tables 1, 8, 9, 10D; Sections 2.4, 3.3, 4):**
  1. **Added Official `TargetScan 7/8 Weighted Context++` to HEK293FT Table 10D:** Using complete `Summary_Counts.all_predictions.txt.zip` (conserved + nonconserved, `1,934/1,934 = 100%` ENST aligned, `12/12` miRNA families, `3,145` non-zero pairs):
     - All-12 (`N = 23,208`): **`r = 0.3597, rho = 0.2268, R² = 0.1220, RMSE = 0.1776, AUROC = 0.5754`** (Webb-6 WCR vs. `GeoTarget-RNA-3UTR`: $\Delta r = +0.0029, p_{\text{WCR}} = 0.7799$ — parity).
     - 10 Seed-Disjoint (`N = 19,340`): **`r = 0.3420, rho = 0.2176, R² = 0.1080`** (Webb-6 WCR vs. `GeoTarget`: $\Delta r = -0.0005, p_{\text{WCR}} = 0.9666$ — parity).
     - 4-Axis Disjoint (`N = 7,250`): **`r = 0.2974, rho = 0.1935, R² = 0.0802`** (Webb-6 WCR vs. `GeoTarget`: $\Delta r = -0.0039, p_{\text{WCR}} = 0.7929$ — parity).
     - 4-Axis Strict Seedless (`N = 4,326`): `r = -0.0274, rho = 0.0007, R² = -0.0268`.
  2. **Verbatim `scanMiR 1.12.0` `b` Parameterization Verification:** Printed `scanMiR:::.aggregate_miRNA` directly from installed Bioconductor `scanMiR 1.12.0` (`R 4.4.2`): `repression = log2(1 + exp(b) * N_bg) - log2(1 + exp(b) * N)`. With default `b = 0.5735`, `exp(b) = 1.7745` (`3.094×` linear `b`), fully explaining `scanMiR`'s fixed amplitude over-dispersion and negative uncalibrated $R^2$.
  3. **Scale-Invariant Pearson $r^2$ & Candid HEK293FT `scanMiR` Wins:** Reported scale-invariant $r^2$ in Tables 8 & 10D (`HeLa Full 0.0577`, `HeLa Disjoint 0.0500`, `HEK12 0.0896`, `HEK10 0.0921`, `HEK4ax 0.0701`), openly documented where panel-centered `scanMiR` exceeds `GeoTarget-RNA-3UTR` on HEK293FT 10-Seed-Disjoint (**Spearman $\rho = 0.2295$ vs. `0.1934`**, AUROC `0.6242` vs. `0.6093`) and 4-Axis Strict Seedless (`r = 0.1020, rho = 0.1228`), and explicitly stated the endogenous-HeLa vs. low-endogenous-HEK293FT + 3' UTR-only (no ORF) + `mir133` 1-nt 5'-isomiR scope boundaries.

---

### R4-5. BibTeX Primary-Source Fixes, Blank Author, Repository Link, & Clean PDF Build
- **Primary-Source BibTeX Corrections (`deliverables_unified/audit/references_verified.bib`):**
  - Fixed `shen2024rhofold`: exact 17 published *Nature Methods* authors (removed E2Efold-3D preprint author `Zhangzhi Peng`), added PMID `39572716` / PMCID `PMC11621015`.
  - Fixed `yang2024tecmitarget`: exact *BMC Biology* article number `159` (not `157`), added PMID `38643080` / PMCID `PMC11032603`.
  - Fixed `zacharopoulou2025microtcnn`: exact 10 *NAR* authors, added PMID `39737571` / PMCID `PMC11685103`.
  - Added verified entries: `kline2012score` (`10.1515/2156-6674.1006`), `webb2023reworking` (`10.1111/caje.12661`), `lin2014hek293` (`10.1038/ncomms5767`), and `mayr2017utr` (`10.1146/annurev-genet-120116-024704`, PMID `28853924`).
- **Production & Double-Blind Hygiene:** Compiled clean binary `deliverables_unified/paper/main.pdf` and `deliverables_unified/thesis/main.pdf` with zero LaTeX/BibTeX warnings, blank author fields (`\author{}` + `pdfauthor={}`), `https://github.com/reogine/GeoTarget-RNA-Clean` in Data/Code Availability, and `13/13 PASS` on `tests_e2e_unified/run_e2e_suite.py --tier 1,2,3,4 --strict --recompile`.

---

## Round 2 / Round 3 Forensic Audit Resolutions (Table Numbers Synchronized to `paper/main.pdf`)

### R3-1. Stage 1 Table 7A — Exact `miRBind2` (`147,249` Params) Retraining on Identical 2.17M `miRBench v7` Split & Klimentova Lift Clarification
- **Resolution (`mirbench_scale_experiment/outputs/mirbind2_v7_retrained_eval.json`, Tables 5, 6, 7A; Figures 1B, 4B):**
  1. Retrained the exact official `BioGeMT/miRBind_2.0` `PairwiseOneHotCNN` (`147,249` params via `nn.Linear(18,8)` incl. 8 biases, `28 × 50 × 17` pairwise one-hot input, `Adam(lr=0.001)`, `BCELoss`, global batch `256`, early stopping patience `6` on `val_AUPRC`) on our exact `2,173,137`-row `miRBench v7` split (`val_disjoint = 3,282`), converging at **Epoch 12 (`val_AUPRC = 0.8765`, `val_APS = 0.8766`)** with `5.96e-08` forward parity.
  2. Kept **both** `miRBind2 (Official v5, 147K)` and `miRBind2 (v7-Retrained, 147K)` side-by-side in **Table 7A**, alongside `MB-DuplexOnly (Seed 42)`:
     - `Manakov2022_leftout` (`N = 20,054`): `miRBind2 (v7)` APS `0.8714` (non-canonical `0.6435`) vs. `miRBind2 (v5)` `0.8745` (`0.6483`). `MB-NoGraph LUPI` 4-seed (`0.8796`), Seed 42 (`0.8781`), and `MB-DuplexOnly` (`0.8776`) ALL significantly outperform `v7`-retrained `miRBind2` (family $p_{\text{Holm}} = 0.0020$, joint $m=23$ $p_{\text{Holm}} = 0.0115$).
     - `Klimentova2022_test` (`N = 954`): explicitly clarified that $\Delta = +0.0336$ ($p_{\text{Holm}} = 0.0035$) is the **corpus-scaling lift over `v26` (`0.8483 -> 0.8819`)**, not over `miRBind2`.

### R3-2. Stage 1 Table 7B — Deletion of Corrupted `v5 ∩ v7` Join, Complete Balanced `miRBench v5`, Native Zenodo `20612339` on `v7`, & Removal of Zero-LM `DeepExoMir` Probe
- **Resolution (`mirbench_scale_experiment/outputs/mirbench_table8b_balanced.json`, Tables 2, 4, 7A, 7B; Figure 1A):**
  1. Completely deleted the corrupted `v5 ∩ v7` inner join (`N = 505 / 500 / 176,738`) and withdrew the false `DeepExoMir-Lite` `Hejret` collapse claim; removed the Zero-LM `DeepExoMir` probe from Tables 2 & 4 and Figure 1A.
  2. **Table 7B** evaluates complete 1:1 balanced `miRBench v5` (`Klimentova` 954, `Hejret` 965, `Manakov_test` 327,129; exact/target overlap vs. `v7` train: `7/210`, `0/0`, `0/6`), documenting `DeepExoMir-Lite`'s v5 Macro APS lead (`0.8631`) and the symmetric `v5`/`v7` negative-generation mirror shift.
  3. Scored native Zenodo `20612339` checkpoints (`TargetScanCNN`, `InteractionAwareModel`, `TargetNet`) on complete balanced `v7` in **Table 7A**.

### R3-3. Stage 2 Biochemical Baseline — Withdrawal of Broken `BiochemCNN` (`0.1866`) & Addition of Verified Bioconductor `scanMiR 1.12.0`
- **Resolution (`peer_review_revisions/outputs/stage2_scanmir_benchmark.json`, Tables 1, 8, 9, 10D; Figure 5):**
  - Completely withdrew broken `BiochemCNN` (`0.1866 / -1.5166`) everywhere; ran official Bioconductor `scanMiR 1.12.0` + `scanMiRData 1.12.0` (`R 4.4.2`, DNA `T` alphabet, `18/19` exact miRNA matches), reporting raw & panel-centered base-2 $\log_2$ scores + scale-invariant Pearson $r^2$.

### R3-4. Stage 2 Statistical Rigor & Mechanistic Diagnostics (`stage2_round3_diagnostics.json`, Tables 9 & 10A–E)
- Implemented few-cluster-valid **Webb 6-point restricted wild cluster bootstrap** ($B = 9{,}999$, studentized CGM $V_3$, Table 9), published the **4-column Zero-Test-Seed OLS calibration table** confirming `24.1%–25.0%` SD shrinkage lifting $\beta$ from `0.8199` to `1.0505` (Table 10C), added 3-seed **`No_10D_Aux`** (`0.3038 / 0.2897`) and **`Random_Stage1_Weights`** (`0.2853 / 0.2710`) ablations (Table 10A), and measured real wall-clock Stage-2 latency (Table 10E).

### R3-5. Text, Provenance, Calibration, & Dual Licensing Cleanups
- Removed `miRTarBase` from `v26` provenance (Phase I `RiNALMo LoRA` pilot only), stated exact `290,825` cleanroom positives and seen-miRNA Sammut APS (`0.6389` vs. `0.6383`), noted unnormalized LUPI loss weights (`sum 1.10`), reported `Klimentova` Bayes ECE (`0.1142 -> 0.0410` `v26`, `0.0322` `MB-NoGraph`), standardized **"prior-matched analytical calibration (requiring known or EM-estimated $\pi_{\text{target}}$)"**, tightened standalone MIT PyTorch vs. external `ViennaRNA` commercial license wording, documented exact `GSE140218` `1,934`-gene pipeline + `HEK293FT/HEK293T` clonal relationship (`lin2014hek293`), and discussed split-end `1.5kb + 1.5kb` windowing (`grimson2007mirna, mayr2017utr`).

---

## Summary of Earlier Round-1 Resolutions (Retained & Verified, Synchronized to `paper/main.pdf` Tables 1–10)

| Concern | Status & Verified Artifacts |
|---|---|
| **Major #1** — Scoped Phase I Pilot Framing | **Retained & Updated:** Phase I pilots (`RhoFold+`, `RiNALMo LoRA`, `v1`) framed strictly as internal diagnostic prototypes; balanced `miRBench v5` `DeepExoMir-Lite` & `DeepExoMir v19` in Table 7B; `DuplexFM` and `MiRformer` cited. |
| **Major #2** — TargetScan Labeling & Biochemical Engine | **Updated in R3–R4:** Relabeled `TargetScan 7/8 Weighted Context++` (added to HEK293FT Table 10D); withdrew broken `BiochemCNN` (`0.1866`); added verified Bioconductor `scanMiR 1.12.0` with verbatim `.aggregate_miRNA` formula & scale-invariant $r^2$. |
| **Major #3** — Stage 2 Few-Cluster Inference | **Upgraded in R3–R4:** Replaced legacy i.i.d. tests with **Webb 6-point restricted wild cluster bootstrap (`B = 9,999`, studentized CGM $V_3$, citing Kline & Santos 2012, MacKinnon et al. 2021/2023, Webb 2023)** in Table 9; restricted significance claims strictly to HeLa $\rho$ and Disjoint $R^2$. |
| **Major #4** — Cross-Stage Leakage & HEK293FT Transfer | **Retained & Expanded in R3–R4:** Added 4-column Zero-Seed OLS shrinkage table (`24.1% / 25.0%`, Table 10C), `No_10D_Aux` & `Random_Stage1_Weights` ablations (Table 10A), HEK293FT `TargetScan 7/8` (Table 10D), exact `GSE140218` pipeline, and `HEK293FT/HEK293T` clonal disclosure (`lin2014hek293`). |
| **Major #5** — Tighter TOST, Single-Seed Fairness, Latency, & 2.17M Scaling | **Expanded in R3–R4:** Added exact `v7`-retrained 147,249-param `miRBind2` side-by-side in Table 7A, elevated `MB-DuplexOnly` (`23.54 ms/pair`), populated all `±0.5% / ±1.0%` TOST + joint `m=23` Holm in Table 6, and fixed Stage 2 `concat RNAfold` vs. 1t/48t timing in Table 10E. |
| **Major #6** — All Four `miRBench v7` Test Sets & `DeepExoMir` | **Expanded in R3–R4:** Complete balanced `v7` (Table 7A) + complete balanced `v5` (Table 7B, zero inner-join) + native Zenodo `20612339` baselines + Zero-LM `DeepExoMir` removed from Tables 2 & 4. |
| **Major #7** — Strict Seedless Decomposition, 3kb Cap, & Aggregator Ablations | **Expanded in R3–R4:** 9-variant Stage 2 ablation (Table 10A), 3kb long-UTR lift (`0.2858 -> 0.3001`, Table 10B), split-end `1.5kb+1.5kb` APA/Conv1D caveats (`grimson2007mirna, mayr2017utr`), and full-UTR 3-way seed decomposition (Table 8). |
| **Major #8** — `v26` 7,157-Row Accounting, Sammut & Target-Only Audits | **Expanded in R3–R4:** `509,849 + 56,650 + 7,157 = 573,656`, exact `290,825` cleanroom positives, `59.22%` non-3'UTR positives vs. `100%` 3'UTR negatives, seen-miRNA Sammut APS (`0.6389` vs. `0.6383`), and zero-miRNA target-only HGB audit (`0.5615` val $\to$ `0.4889` 3'UTR-only / `0.5073` blind `Manakov_leftout`). |
| **Major #9** — Complete Specs (`Table 1`) & Dual Licensing | **Tightened in R3–R4:** Unnormalized LUPI weights (`sum 1.10`), `v7`-retrained `miRBind2` (`nn.Linear(18,8)`), exact `Stage2WindowEncoder` pre-FiLM spec, `scanMiR` `.aggregate_miRNA` formula, and MIT vs. external `ViennaRNA` commercial license disclosure. |
| **Major #10** — Prior-Matched Calibration & Complete Holm Families | **Expanded in R3–R4:** Prior-matched analytical calibration sweep ($\pi \in [0.01, 0.50]$), `Klimentova` Bayes ECE (`0.1142 -> 0.0410`, `MB-NoGraph` `0.0322`), and complete family + joint `m=23` Holm-Bonferroni in Table 6. |
