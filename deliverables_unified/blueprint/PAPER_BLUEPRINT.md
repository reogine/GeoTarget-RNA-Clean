# Paper & Doctoral Thesis Blueprint: The Complete Scientific Making of GeoTarget-RNA

## 1. Title & Scientific Arc
**Title:** *GeoTarget-RNA: Dissecting Sequence, Structural, Foundation-Model, and Biophysical Inductive Biases from AGO2 Duplex Binding to Full-Length 3' UTR Repression*

### Four-Phase Empirical Discovery Arc
1. **Phase I — Diagnostic Engineering Pilots & Corpus Hygiene (`v26` $N=573,656$ = 509,849 train [325,489 pos, $\pi=0.6384$] + 56,650 val + 7,157 quarantined `Manakov2022::leftout`, drawn strictly from chimeric `Manakov2022` eCLIP and `Hejret2023` CLASH with zero `miRTarBase` rows):**
   - **Target-Region Confound & Zero-miRNA Sanity Check:** `v26`'s 63.84% positive prevalence arose because upstream filtering restricted 100% of negatives (207,653) to `three_prime_utr`-containing annotations whereas 216,734/366,003 (59.22%) positives came from non-3'UTR regions (`intron`, `exon`, `five_prime_utr`, `NA`), giving a region-label oracle AUROC of 0.7961 (APS 0.8524). While Sammut's miRNA-only Decision Tree detects no miRNA frequency shortcut (seen-miRNA `v26` val APS 0.6389 vs. null 0.6383, AUROC 0.5027 `v26`, 0.4940 clean-room, 0.5086 `miRBench v7`), it is blind to target-side shortcuts: a zero-miRNA 346D target-only `HistGradientBoosting` classifier reaches val AUROC 0.5615 (APS 0.6998) on `v26` clean-room, collapsing to 0.4889 on 3'UTR-only val rows and 0.5073 on blind `Manakov2022_leftout` (vs. 0.4320 on region-matched `miRBench v7`). Stage 2 freezes `v26` clean-room Stage-1 weights; re-freezing 2.17M `v7` weights is noted as future work.
   - **3D Atomic Coordinates vs. 2D Secondary Structure (`GeoTarget-RNA-3D` Pilot):** Unrelaxed single-chain `RhoFold+` spatial GNNs degraded validation precision (0.5017 peak / 0.4958 Epoch 5 APS) compared with matched 2D `ViennaRNA` graphs (0.5674 peak / 0.5572 Epoch 5 APS).
   - **1D RNA/DNA Language-Model Pilots (`RiNALMo LoRA`, `64D` vs `1280D`):** `RiNALMo + LoRA` trained on `miRTarBase 1:1` (Phase I pilot only) scored 0.9407 APS internally but dropped to 0.6961 on `Klimentova2022` and 0.7517 on `ENCORI`; 64D PCA matched unprojected 1280D embeddings (0.7811 vs. 0.7801 Klimentova APS).
   - **Foundation-Model GNN Bottlenecks (`GeoTarget-RNA v1`):** Clean-room `v1` (0.8351 Manakov APS, 0.5456 non-canonical APS) suffered from DNA-tokenizer uracil fragmentation (13.95 DNA tokens $\to$ 53.31 RNA tokens with 15.13 `<unk>` per dimer) and target-only graph truncation ($u,v < 50$). All Phase I pilots are framed strictly as internal diagnostic prototypes rather than general disqualifications of RNA foundation models or 3D structure.
2. **Phase II — Iterative Engineering of `GeoTarget-RNA` (`v1` $\to$ `v5`, 2,432,053 Active Params):**
   - Progressive introduction of Cartesian $50\times 26$ duplex grids (`v2`: 0.8642 APS), 1-nt `ViennaRNA` stem-openness masks (`v3`: 0.8662 APS), 21-ch Skewed Antiparallel Locus grids $k=i+j$ (`v4`: 0.8697 APS), and 22-ch Skewed + 19-ch Cartesian Dual-Geometry fusion with $30\text{D}\to 6\text{D}$ Tri-Level LUPI FiLM distillation (using 5 unnormalized loss weights $0.45, 0.25, 0.10, 0.15, 0.15$ summing to $1.10$; `v5`: 0.8706 APS, uniform 1/6 ensemble 0.8707, non-canonical 0.6356), with prior-matched analytical calibration (requiring known or EM-estimated $\pi_{\text{target}}$, $-\Delta = -0.5684$ at $\pi=0.50$) cutting balanced-cohort ECE from 0.0991 to 0.0240.
3. **Phase III — Structural Pruning (`GeoTarget-RNA-NoGraph`, 2,134,197 Active Params; `MB-DuplexOnly` Primary Scalable Variant), Strict 2D-Disjoint Cleanroom, Full `miRBench v7` (`2.17M`), & Complete Balanced `miRBench v5`:**
   - Zeroing the 2D duplex branch collapses `v5` to 0.7741 APS, whereas pruning `v5`'s `NT-2.5B` graph branch (`GeoTarget-RNA-NoGraph`, unlike `RNA-FM`, zero LM weights; standalone MIT-licensed PyTorch code/weights vs. external `ViennaRNA` custom license where commercial product use requires ViennaRNA author permission: 29.60 ms/pair 1-thread CPU incl. 10.27 ms `ViennaRNA` vs. `MB-DuplexOnly` 23.54 ms/pair and `miRBind2` 147,249 params at 2.84 ms/pair) reaches 0.8713 (Seed 42) and 0.8714 (5-seed vs. 0.8710 3-seed `Full v5`).
   - Strict 2D block-disjoint `v26` retraining ($N=455,544$ train with exact 290,825 positives, $N=4,530$ val, $N=106,425$ dropped) yields 0.8711 5-seed APS (AUROC 0.8332, Seed 42 0.8701, Bayes ECE 0.0190 vs. raw 0.0962) on `Manakov2022_leftout` ($N=20,054$, target-disjoint $N=18,952$)—TOST-equivalent within $\pm 0.01$ APS ($p=0.0115$, failing tight $\pm 0.005$ TOST at $p=0.3048$) to `miRBind2` (0.8745), beating `miRBenchCNN` (0.8603) and `Physics6D` (0.8342; non-canonical 0.6358 vs. 0.5384). Prior-matched analytical calibration maintains ECE = 0.0022 at $\pi=0.01$ vs. 0.3096 for a fixed $\pi=0.50$ shift and 0.2764 for unadjusted `miRBind2`, and reduces cross-lab `Klimentova2022_test` ECE on `v26` from 0.1142 to 0.0410. While `NoGraph LUPI` beats `Native 6D` ($p_{\text{Holm}}=0.0150$), it does not significantly outperform `DuplexOnly` on `Manakov2022_leftout` ($p_{\text{Holm}}=0.2949$). On `v26`, cross-lab `Klimentova2022_test` ($N=954$, 880 seen-miRNA rows) was 0.8480 vs. `miRBind2` 0.8823.
   - **Scaling to Official `miRBench v7` (`N=2,173,137` 2D-disjoint train, `N=3,282` disjoint val, 57 `Klimentova` overlaps purged), Elevating `MB-DuplexOnly`, & Exact `v7`-Retrained `miRBind2`:** Retraining the exact official 147,249-parameter `miRBind2` (`PairwiseOneHotCNN`, `nn.Linear(18,8)` incl. 8 biases) on the identical `2.17M` `v7` split yields `Manakov2022_leftout` APS 0.8714 (non-canonical 0.6435), `Klimentova2022_test` 0.8883, `Manakov2022_test` 0.8770, and `Hejret2023_test` 0.8803. On `Manakov2022_leftout`, `MB-NoGraph LUPI` 4-seed (**0.8796**), Seed 42 (**0.8781**), and **`MB-DuplexOnly` (Seed 42: 0.8776 Manakov LO, 0.8880 Klimentova, 0.8788 Manakov Test; 4-set Macro APS 0.8816 vs. `MB-NoGraph S42` 0.8802 at 23.54 ms/pair)** ALL significantly outperform `v7`-retrained `miRBind2` under both family Holm ($p_{\text{Holm}}=0.0020$) and joint $m=23$ Holm across all 23 Stage-1 comparisons ($p_{\text{Holm},m=23}=0.0115$), while 4-seed `MB-NoGraph` also beats official `v5` `miRBind2` (0.8745, $p_{\text{Holm}}=0.0035$, joint $m=23$ $p=0.0115$; non-canonical **0.6620** vs. 0.6483). Because `MB-DuplexOnly` drops 6D FiLM altogether and leads single-seed `MB-NoGraph S42` on Klimentova (+0.0061) and Macro APS (+0.0014), we elevate `MB-DuplexOnly` as our primary scalable Stage-1 architecture alongside `MB-NoGraph` and frame 6D FiLM + LUPI as a small-corpus regularizer redundant at 2.17M scale. On `Klimentova2022_test`, scaling from `v26` to `2.17M` lifts Seed 42 from `0.8483` to **0.8819** (corpus-scaling lift $\Delta=+0.0336$, $p_{\text{Holm}}=0.0035$ over `v26`, NOT over `miRBind2`) and 4-seed to **0.8888** (Bayes ECE 0.0322, parity with `v7`-retrained `miRBind2` 0.8883; LUPI prevents `6D FiLM` cross-lab overfitting by +0.0250 APS, $p_{\text{Holm}}=0.0035$). `MB-NoGraph` leads `Manakov2022_test` ($N=324,171$: **0.8812** vs. `v5` 0.8746 and `v7` 0.8770) and achieves $\pm 0.01$ TOST parity on CLASH `Hejret2023_test` ($N=1,018$: **0.8818** vs. `v5` 0.8825 TOST $p=0.0240$ and `v7` 0.8803 TOST $p=0.0375$).
   - **Complete 1:1 Balanced `miRBench v5` (`Table 7B`, Zero Inner-Join Truncation):** Replacing any version-intersection join with complete balanced `miRBench v5` (`Klimentova` 954, `Hejret` 965, `Manakov_test` 327,129; overlap vs. `2.17M v7` train audited at 7/0/0 exact pairs and 210/0/6 targets), `DeepExoMir-Lite` (650M `RiNALMo`, trained on pooled `v5` Manakov+Hejret+Klimentova + `PhyloP`) leads balanced v5 Macro APS (0.8631) with AUROC 0.8484 (`Klimentova`), 0.8556 (`Hejret`), and 0.8301 (`Manakov_test`) vs. `v7`-trained `MB-NoGraph` 4-seed (0.8483 `Hejret`, 0.8216 `Manakov_test`), exposing a symmetric `v5`/`v7` negative-generation mirror shift.
4. **Phase IV — Full-Length 3' UTR Gene Silencing (`GeoTarget-RNA-3UTR`, 454,781 Params, Hybrid Pretrained-Embedding + 10D/4D Biophysical Architecture), Verified Bioconductor `scanMiR`, TargetScan 8.0 on HEK293FT, Webb-6 WCR Bootstrap, & Exact Stage-2 Latency:**
   - Zero-shot site scoring (`AllWin` $r=0.1014$, `MaxSite` $r=0.2236$) trails canonical seed counting ($r=0.2601$) on `McGeary2019` HeLa ($N=54,920$).
   - Trained on 4-axis 2D block-disjoint `Agarwal2015` ($N=168,907$ train, $N=10,790$ val, $N=85,483$ dropped) over frozen `v26` pre-FiLM `NoGraph.encode_duplex` + `DuplexOnly` windows (zero 6D `RNAduplexfold`, zero stubbed FiLM, pair-specific non-amortizable `concat RNAfold`), `GeoTarget-RNA-3UTR` achieves $r=0.3110$ ($\rho=0.2222$, $R^2=0.0852$, AUROC 0.6190; 3kb cap without retraining $r=0.3163$, $R^2=0.0886$, long-UTR $>2$kb $r$ 0.2858 $\to$ 0.3001) vs. `miRBind2-3UTR V4` ($r=0.3066$, $\rho=0.1977$, $R^2=0.0696$; 7/7 miRNAs). Under few-cluster-valid Webb-6 WCR ($B=9{,}999$, studentized CGM $V_3$ on uncentered null-restricted scores $z_i = \Delta\hat{\theta} + (\psi_{a,i}-\psi_{b,i})$), Pearson $r$ vs. `miRBind2-3UTR V4` is statistically at parity at $G=7$ ($p_{\text{WCR}}=0.5872$ Full / 0.2521 Disjoint; $G^*\approx 2.04$), with significant wins restricted strictly to HeLa Spearman $\rho$ ($p_{\text{WCR}}=0.0110$ Full / 0.0092 Disjoint) and UTR-Disjoint $R^2$ ($p_{\text{WCR}}=0.0319$). Against verified Bioconductor `scanMiR 1.12.0` (3' UTR-only scope, native `.aggregate_miRNA` $\log_2(1+e^b N_{\text{bg}})-\log_2(1+e^b N)$ with $e^{0.5735}=1.7745$: panel-centered $r=0.2402$, scale-invariant $r^2=0.0577$, raw $r=0.1956$; 6/7 HeLa $r$ wins, $p_{\text{WCR}}=0.0243$), `GeoTarget-RNA-3UTR` leads HeLa $r$ and matches `TargetScan 7/8 Weighted Context++` ($r=0.3005$ vs. 0.3075, $p_{\text{WCR}}=0.4328$; `miRBind2` 0.3011) on TargetScan-aligned pairs ($N=40,029$) while scoring all 14,891 unaligned transcripts.
   - Removing 21,474 (39.10%) `Agarwal2015`-overlapping rows ($N=33,446$ disjoint) preserves the pattern ($r=0.2980$, $\rho=0.2159$, $R^2=0.0714$ vs. `miRBind2` $r=0.2882$, $R^2=0.0541$; `scanMiR` centered $r=0.2235$, $p_{\text{WCR}}=0.0154$; `TargetScan 7/8` $r=0.2878$). Full-UTR seed decomposition separates `Canonical 7mer/8mer` ($N=12,072$: `TS 7/8` $r=0.3529$ vs. `GeoTarget` $r=0.3379$), `Marginal 6mer/Offset-6mer` ($N=17,871$: `GeoTarget` $r=0.1932$ vs. `miRBind2` $r=0.1471$), and `Strict Seedless Non-Canonical` ($N=24,977$: `GeoTarget` $r=0.0702$, partial $r=0.0373$ vs. `miRBind2` partial $r=0.0136$).
   - **Input Ablations, Zero-Test-Seed OLS Calibration, Exact Stage-2 Latency, & Cross-Cell-Type HEK293FT (with TargetScan 8.0):** Removing the 10D local aux channel (`No_10D_Aux`, 3-seed) drops $r$ to 0.3038 Full / 0.2897 Disjoint (confirming the Pearson-$r$ edge over raw-sequence `miRBind2-3UTR V4` comes from the 10D+4D biophysical channels), while replacing trained Stage 1 with random weights (`Random_Stage1_Weights`, 3-seed) yields 0.2853 Full / 0.2710 Disjoint (confirming Stage-1 pretraining drives +0.0257/+0.0270 $r$ and superior $R^2$ calibration). Purging 161,691 Stage-1 rows sharing any 6mer/7mer-m8 seed with the 7 test miRNAs preserves repression ($r=0.3023$ full, $r=0.2915$ disjoint) and improves $R^2$ via a 24.1% prediction SD shrinkage lifting OLS slope $\beta$ from 0.8199 to 1.0505. Measured 2kb Stage-2 latency is dominated by non-amortizable pair-specific `concat RNAfold` (328.95 ms/UTR vs. 115.27 ms/UTR target-only reference), giving 2936.35 ms/UTR total (1t) and 158.47 ms/UTR NN (48t) vs. single-threaded `miRBind2-3UTR V4` (76.76 ms/UTR 1t; 76.81 ms/UTR 48t). On blind `12 HEK293FT` transfections (`GSE140218`, 1,934 unique genes, $N=23,208$ pairs), `GeoTarget-RNA-3UTR` achieves $r=0.3625$, $R^2=0.1266$—statistical parity with official `TargetScan 7/8 Weighted Context++` (0.3597 All-12, 0.3420 10-Seed-Disjoint [$p_{\text{WCR}}=0.9666$], 0.2974 4-Axis Disjoint) and non-significant margin over `miRBind2-3UTR V4` ($r=0.3472$, $R^2=0.0946$, All-12 $R^2$ $p_{\text{WCR}}=0.0733$; 4-Axis Disjoint $N=7,250$: $r=0.2935$ vs. 0.2722, $p_{\text{WCR}}=0.2740$). On 10 seed-disjoint miRNAs, `GeoTarget-RNA-3UTR` leads `scanMiR` in Pearson $r$ (0.3415 vs. 0.3034, $p_{\text{WCR}}=0.0183$) whereas `scanMiR` exceeds `GeoTarget-RNA-3UTR` in Spearman $\rho$ (0.2295 vs. 0.1934) and AUROC.

---

## 2. Verified Programmatic Tables (`tab1`–`tab10`)

### Table 1: Generational Evolution of GeoTarget-RNA (`v1` -> `v5`)
| Generation / Pilot | Active Params | Manakov APS | Manakov AUROC | Raw ECE | Bayes ECE | Klim. APS | Klim. AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| RiNALMo LoRA + GATv2 (Pilot) | --- | --- | --- | --- | --- | 0.6961 | 0.6863 |
| 1D PCA-64D GNN Probe (Pilot) | --- | --- | --- | --- | --- | 0.7811 | 0.7327 |
| GeoTarget-RNA v1 (Native 6D) | 265,537 | 0.8351 | 0.7920 | 0.1177 | 0.0208 | 0.8305 | 0.7736 |
| GeoTarget-RNA v2 (Native 6D) | 1,775,773 | 0.8608 | 0.8235 | 0.1182 | 0.0471 | 0.8572 | 0.8202 |
| GeoTarget-RNA v2 (LUPI 6D) | 1,775,773 | 0.8642 | 0.8259 | 0.1076 | 0.0350 | 0.8610 | 0.8268 |
| GeoTarget-RNA v3 (LUPI 6D) | 1,525,325 | 0.8662 | 0.8277 | 0.1057 | 0.0344 | 0.8491 | 0.8050 |
| GeoTarget-RNA v4 (Native 6D) | 2,056,669 | 0.8697 | 0.8325 | 0.1050 | 0.0235 | 0.8529 | 0.8106 |
| GeoTarget-RNA v5 (Native 6D) | 2,432,053 | 0.8686 | 0.8312 | 0.1012 | 0.0231 | 0.8481 | 0.8026 |
| GeoTarget-RNA v5 (Teacher 30D) | 2,432,053 | 0.8702 | 0.8329 | 0.0965 | 0.0200 | 0.8503 | 0.8046 |
| GeoTarget-RNA v5 (LUPI 6D) | 2,432,053 | 0.8706 | 0.8327 | 0.0991 | 0.0240 | 0.8537 | 0.8109 |
| GeoTarget-RNA Uniform 1/6 Ens. | --- | 0.8707 | 0.8329 | 0.1061 | 0.0254 | 0.8582 | 0.8192 |

### Table 2: Controlled & Retrained Branch Ablations and Multi-Seed Ensembles
| Ablation / Multi-Seed Regime | Active Params | Manakov Full APS | Manakov Disj. APS | Non-Can. APS | Bayes Brier | Klim. Full APS | Klim. AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Inference Zeroing: No NT-2.5B Graph | 2,432,053 | 0.8704 | --- | --- | 0.1563 | 0.8540 | 0.8119 |
| Inference Zeroing: No 6D Physics | 2,432,053 | 0.8686 | --- | --- | 0.1602 | 0.8517 | 0.8080 |
| Inference Zeroing: No 2D Duplex | 2,432,053 | 0.7741 | --- | --- | 0.2250 | 0.7784 | 0.7370 |
| Retrained (S42): GeoTarget-RNA-NoGraph (LUPI 6D) | 2,134,197 | 0.8713 | 0.8690 | 0.6386 | 0.1562 | 0.8507 | 0.8080 |
| Retrained (S42): GeoTarget-RNA-NoGraph (Native 6D) | 2,134,197 | 0.8700 | 0.8676 | 0.6354 | 0.1564 | 0.8506 | 0.8026 |
| Retrained (S42): Pure 2D DuplexOnly | 2,017,205 | 0.8692 | 0.8669 | 0.6327 | 0.1573 | 0.8558 | 0.8135 |
| Retrained (S42): No 6D Physics (Duplex + Graph) | 2,249,013 | 0.8685 | 0.8663 | 0.6311 | 0.1576 | 0.8521 | 0.8058 |
| Multi-Seed Ens.: Full v5 LUPI 6D (3 Seeds) | 2,432,053 | 0.8710 | 0.8688 | 0.6339 | 0.1565 | 0.8585 | 0.8191 |
| Multi-Seed Ens.: GeoTarget-RNA-NoGraph LUPI 6D (5 Seeds) | 2,134,197 | 0.8714 | 0.8690 | 0.6347 | 0.1560 | 0.8520 | 0.8089 |

### Table 3: Strict 2D Block-Disjoint Stage 1 Clean-Room Benchmark (`v26`)
| Model / Baseline | Manakov APS | Manakov AUROC | Disjoint APS | Bayes Brier | Raw ECE | Bayes ECE | Klim. APS |
|---|---:|---:|---:|---:|---:|---:|---:|
| GeoTarget-RNA-NoGraph (5-Seed LUPI) | 0.8711 | 0.8332 | 0.8688 | 0.1560 | 0.0962 | 0.0190 | 0.8480 |
| GeoTarget-RNA-NoGraph (Seed 42 LUPI) | 0.8701 | 0.8321 | 0.8677 | 0.1570 | 0.1011 | 0.0249 | 0.8483 |
| GeoTarget-RNA-NoGraph (FixedLUPI S42) | 0.8700 | 0.8321 | 0.8678 | 0.1568 | 0.0935 | 0.0207 | 0.8469 |
| GeoTarget-RNA-NoGraph (5-Seed Native) | 0.8705 | 0.8326 | 0.8682 | 0.1563 | 0.0974 | 0.0185 | 0.8444 |
| GeoTarget-RNA-NoGraph (Seed 42 Native) | 0.8679 | 0.8308 | 0.8656 | 0.1584 | 0.1023 | 0.0243 | 0.8439 |
| FixedTeacher30D (Corrected Slicing) | 0.8689 | 0.8313 | 0.8666 | 0.1573 | 0.0985 | 0.0224 | 0.8449 |
| NoPhysics (Dual-2D + Graph) | 0.8698 | 0.8316 | 0.8675 | 0.1565 | 0.0941 | 0.0186 | 0.8473 |
| DuplexOnly (Pure Dual-2D) | 0.8689 | 0.8301 | 0.8668 | 0.1574 | 0.0958 | 0.0228 | 0.8473 |
| miRBind2 (Official v5 SOTA CNN) | 0.8745 | 0.8376 | 0.8724 | 0.1545 | 0.0271 | 0.0271 | 0.8823 |
| miRBenchCNN | 0.8603 | 0.8214 | 0.8579 | 0.1645 | 0.0344 | 0.0344 | 0.8730 |
| Physics6D (Thermodynamic MLP) | 0.8342 | 0.7898 | 0.8312 | 0.1768 | 0.1156 | 0.0256 | 0.8330 |
| ViennaRNA RNAduplex | 0.7519 | 0.7371 | 0.7487 | 0.2073 | 0.1253 | 0.0373 | 0.7557 |
| CanonicalSeed Hierarchy | 0.7188 | 0.7198 | 0.7146 | 0.1860 | 0.1289 | 0.0305 | 0.6889 |

### Table 4: Bartel Seed-Stratum Progression (`v1` -> `v5` -> `v26` -> `2.17M miRBench`)
| Seed Stratum | N | Canon. Seed | Physics6D | GeoTarget v1 | miRBenchCNN | GeoTarget v5 LUPI | v26 NoGraph (5S) | miRBind2 (v5) | miRBind2 (v7) | MB-NoGraph (2.17M 4S) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8mer | 1,406 | 0.9929 | 0.9976 | 0.9981 | 0.9988 | 0.9994 | 0.9991 | 0.9993 | 0.9974 | 0.9992 |
| 7mer-m8 | 1,470 | 0.9762 | 0.9893 | 0.9842 | 0.9938 | 0.9945 | 0.9951 | 0.9925 | 0.9902 | 0.9952 |
| 7mer-A1 | 666 | 0.9640 | 0.9795 | 0.9710 | 0.9867 | 0.9844 | 0.9848 | 0.9883 | 0.9835 | 0.9880 |
| 6mer | 1,277 | 0.8708 | 0.9377 | 0.9348 | 0.9531 | 0.9625 | 0.9624 | 0.9597 | 0.9558 | 0.9665 |
| Non-Canonical | 15,235 | 0.3572 | 0.5384 | 0.5456 | 0.5950 | 0.6356 | 0.6358 | 0.6483 | 0.6435 | 0.6620 |

### Table 5: Complete Holm-Bonferroni Families & Dual TOST Equivalence
| Paired Comparison | Delta APS | 95% CI Low | 95% CI High | Raw p | Joint Holm p (m=23) | TOST ±0.5% | TOST ±1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| v5 LUPI 6D vs. v1 Native 6D [Manakov] | +0.0355 | +0.0293 | +0.0439 | 0.0005 | 0.0160 | 1.0000 | 1.0000 |
| v5 LUPI 6D vs. v5 Native 6D [Manakov] | +0.0020 | +0.0006 | +0.0034 | 0.0075 | 0.1429 | 0.0010 | 0.0005 |
| NoGraph (5S, Tier 2) vs. Full v5 (3S) [Manakov] | +0.0003 | -0.0002 | +0.0010 | 0.2404 | 1.0000 | 0.0005 | 0.0005 |
| v26 NoGraph (5S) vs. miRBind2 [Manakov] | -0.0034 | -0.0090 | +0.0000 | 0.0535 | 0.5262 | 0.3048 | 0.0115 |
| v26 NoGraph (S42) vs. miRBind2 [Manakov] | -0.0044 | -0.0103 | -0.0010 | 0.0065 | 0.1079 | 0.4383 | 0.0335 |
| v26 NoGraph (S42) vs. NoGraph Native [Manakov] | +0.0022 | +0.0010 | +0.0039 | 0.0025 | 0.0280 | 0.0010 | 0.0005 |
| v26 NoGraph (S42) vs. FixedTeacher30D [Manakov] | +0.0012 | +0.0001 | +0.0027 | 0.0405 | 0.4498 | 0.0005 | 0.0005 |
| v26 NoGraph (S42) vs. DuplexOnly [Manakov] | +0.0012 | -0.0005 | +0.0027 | 0.1474 | 0.8676 | 0.0005 | 0.0005 |
| v26 NoGraph (S42) vs. NoPhysics [Manakov] | +0.0003 | -0.0014 | +0.0016 | 0.7571 | 1.0000 | 0.0005 | 0.0005 |
| v26 NoGraph (S42) vs. miRBenchCNN [Manakov] | +0.0098 | +0.0042 | +0.0163 | 0.0005 | 0.0520 | 0.9500 | 0.4698 |
| v26 NoGraph (S42) vs. Physics6D [Manakov] | +0.0358 | +0.0284 | +0.0452 | 0.0005 | 0.0160 | 1.0000 | 1.0000 |
| MB-NoGraph (4S) vs. miRBind2 (v7) [Manakov] | +0.0082 | +0.0053 | +0.0098 | 0.0005 | 0.0115 | 0.9855 | 0.0155 |
| MB-NoGraph (S42) vs. miRBind2 (v7) [Manakov] | +0.0067 | +0.0034 | +0.0085 | 0.0005 | 0.0115 | 0.8131 | 0.0005 |
| MB-DuplexOnly (S42) vs. miRBind2 (v7) [Manakov] | +0.0062 | +0.0025 | +0.0083 | 0.0005 | 0.0115 | 0.7056 | 0.0005 |
| MB-NoGraph (4S) vs. miRBind2 (v5) [Manakov] | +0.0051 | +0.0018 | +0.0072 | 0.0005 | 0.0115 | 0.4828 | 0.0005 |
| MB-NoGraph (S42) vs. miRBind2 (v5) [Manakov] | +0.0036 | -0.0001 | +0.0058 | 0.0585 | 0.5262 | 0.1139 | 0.0005 |
| MB-NoGraph (S42) vs. miRBenchCNN [Manakov] | +0.0178 | +0.0120 | +0.0265 | 0.0005 | 0.0115 | 1.0000 | 0.9970 |
| MB-NoGraph (S42) vs. DuplexOnly [Manakov] | +0.0004 | -0.0008 | +0.0020 | 0.5112 | 1.0000 | 0.0005 | 0.0005 |
| MB-NoGraph (S42) vs. Native [Klimentova] | +0.0250 | +0.0041 | +0.0684 | 0.0005 | 0.0115 | 0.9455 | 0.6577 |
| MB-NoGraph (S42) vs. v26 NoGraph [Klim. Scale] | +0.0336 | +0.0111 | +0.0739 | 0.0005 | 0.0115 | 0.9980 | 0.9850 |
| MB-NoGraph (4S) vs. miRBind2 (v7) [Klimentova] | +0.0005 | -0.0133 | +0.0119 | 0.8481 | 1.0000 | 0.3173 | 0.0695 |
| MB-NoGraph (4S) vs. miRBind2 (v7) [Hejret] | +0.0015 | -0.0065 | +0.0108 | 0.7051 | 1.0000 | 0.2224 | 0.0375 |
| MB-NoGraph (4S) vs. miRBind2 (v5) [Hejret] | -0.0007 | -0.0094 | +0.0096 | 0.8921 | 1.0000 | 0.1774 | 0.0240 |

### Table 6: Stage 2 Full-UTR Silencing, Bioconductor `scanMiR`, 3kb Cap, & Strict Seedless Cohorts
| Cohort | Model | Pearson r | Spearman rho | R2 | Repr. AUROC | Repr. AP |
|---|---|---:|---:|---:|---:|---:|
| Full McGeary2019 | GeoTarget-RNA-3UTR (3kb cap, 3S) | 0.3163 | 0.2255 | 0.0886 | 0.6220 | --- |
| Full McGeary2019 | GeoTarget-RNA-3UTR (2kb cap, 3S) | 0.3110 | 0.2222 | 0.0852 | 0.6190 | 0.4797 |
| Full McGeary2019 | GeoTarget-RNA-3UTR (Seed 42) | 0.3105 | 0.2256 | 0.0709 | 0.6199 | 0.4813 |
| Full McGeary2019 | miRBind2-3UTR V4 (3kb cap) | 0.3066 | 0.1977 | 0.0696 | 0.6055 | 0.4733 |
| Full McGeary2019 | scanMiR (Panel-Centered log2) | 0.2402 | 0.1879 | -1.0927 | 0.5883 | 0.4464 |
| Full McGeary2019 | scanMiR (Raw log2) | 0.1956 | 0.1331 | -6.5895 | 0.5833 | 0.4170 |
| Full McGeary2019 | CanonicalSeed Weighted Count | 0.2601 | 0.1924 | --- | 0.5915 | 0.4204 |
| Full McGeary2019 | 0-Shot GeoTarget-NoGraph (MaxSite) | 0.2236 | 0.1520 | --- | 0.5950 | 0.4408 |
| Full McGeary2019 | 0-Shot GeoTarget-NoGraph (AllWin) | 0.1014 | 0.0647 | --- | 0.5544 | 0.3973 |
| TargetScan-Aligned | GeoTarget-RNA-3UTR (2kb cap, 3S) | 0.3075 | 0.2192 | 0.0855 | 0.6179 | 0.4787 |
| TargetScan-Aligned | miRBind2-3UTR V4 | 0.3011 | 0.1920 | 0.0767 | 0.6032 | 0.4698 |
| TargetScan-Aligned | TargetScan 7/8 Weighted Context++ | 0.3005 | 0.2073 | 0.0769 | 0.5857 | 0.4329 |
| TargetScan-Aligned | TargetScan 7/8 Unweighted Context++ | 0.2931 | 0.2003 | 0.0573 | 0.5851 | 0.4284 |
| TargetScan-Aligned | scanMiR (Panel-Centered log2) | 0.2381 | 0.1852 | -0.99851 | 0.5868 | 0.4459 |
| Strictly UTR-Disjoint | GeoTarget-RNA-3UTR (3kb cap, 3S) | 0.3012 | 0.2188 | 0.0736 | 0.6173 | --- |
| Strictly UTR-Disjoint | GeoTarget-RNA-3UTR (2kb cap, 3S) | 0.2980 | 0.2159 | 0.0714 | 0.6145 | 0.4748 |
| Strictly UTR-Disjoint | miRBind2-3UTR V4 | 0.2882 | 0.1879 | 0.0541 | 0.6000 | 0.4689 |
| Strictly UTR-Disjoint | TargetScan 7/8 Weighted Context++* | 0.2878 | 0.2042 | 0.0673 | 0.5876 | 0.4378 |
| Strictly UTR-Disjoint | scanMiR (Panel-Centered log2) | 0.2235 | 0.1773 | -1.2429 | 0.5821 | 0.4403 |
| Strictly UTR-Disjoint | scanMiR (Raw log2) | 0.1881 | 0.1326 | -7.6677 | 0.5816 | 0.4160 |
| Canonical 7mer/8mer | TargetScan 7/8 Weighted Context++* | 0.3529 | 0.3529 | 0.1187 | 0.6714 | 0.6774 |
| Canonical 7mer/8mer | miRBind2-3UTR V4 | 0.3450 | 0.3147 | 0.0646 | 0.6503 | 0.6360 |
| Canonical 7mer/8mer | GeoTarget-RNA-3UTR (2kb cap, 3S) | 0.3379 | 0.3184 | 0.0855 | 0.6528 | 0.6322 |
| Canonical 7mer/8mer | scanMiR (Panel-Centered log2) | 0.2356 | 0.2331 | -1.5447 | 0.6062 | 0.5895 |
| Marginal 6mer/Offset | GeoTarget-RNA-3UTR (2kb cap, 3S) | 0.1932 | 0.1731 | 0.0301 | 0.5923 | 0.4126 |
| Marginal 6mer/Offset | miRBind2-3UTR V4 | 0.1471 | 0.1162 | 0.0029 | 0.5648 | 0.3915 |
| Marginal 6mer/Offset | scanMiR (Panel-Centered log2) | 0.1009 | 0.1114 | -1.1527 | 0.5392 | 0.3607 |
| Marginal 6mer/Offset | TargetScan 7/8 Weighted Context++* | 0.0339 | 0.0265 | -0.0110 | 0.5031 | 0.3175 |
| Strict Seedless Non-Can. | GeoTarget-RNA-3UTR (2kb cap, 3S) | 0.0702 | 0.0894 | -0.0037 | 0.5332 | 0.2908 |
| Strict Seedless Non-Can. | scanMiR (Panel-Centered log2) | 0.0615 | 0.0673 | -0.8522 | 0.5080 | 0.2794 |
| Strict Seedless Non-Can. | miRBind2-3UTR V4 | 0.0545 | 0.0707 | -0.0043 | 0.5131 | 0.2817 |
| Strict Seedless Non-Can. | TargetScan 7/8 Weighted Context++* | 0.0376 | 0.0021 | -0.0377 | 0.5041 | 0.2772 |

*Note:* `scanMiR 1.12.0` scale-invariant Pearson $r^2$ is 0.0577 (Full) and 0.0500 (UTR-Disjoint).

### Table 7: Stage 2 Per-miRNA Breakdown & Webb 6-Point Restricted Wild Cluster Bootstrap
| Unseen Test miRNA | N_full | N_TS | GT r | MB2 r | scanMiR r | TS7/8 Wt r* | GT rho | MB2 rho | scanMiR rho | TS7/8 Wt rho* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hsa-let-7c-5p` | 7,965 | 5,943 | 0.3172 | 0.3157 | 0.3043 | 0.2798 | 0.1948 | 0.1820 | 0.2191 | 0.1896 |
| `hsa-miR-103a-3p` | 7,457 | 5,378 | 0.3164 | 0.3153 | 0.2357 | 0.2781 | 0.2317 | 0.2227 | 0.2075 | 0.1928 |
| `hsa-miR-106b-5p` | 7,867 | 5,559 | 0.3920 | 0.3893 | 0.3213 | 0.4019 | 0.2611 | 0.2517 | 0.2027 | 0.2444 |
| `hsa-miR-16-5p` | 7,882 | 5,658 | 0.3224 | 0.3207 | 0.3099 | 0.2871 | 0.3018 | 0.2724 | 0.2708 | 0.2251 |
| `hsa-miR-200a-3p` | 7,889 | 5,769 | 0.3757 | 0.3647 | 0.3784 | 0.3781 | 0.2568 | 0.2499 | 0.3066 | 0.2692 |
| `hsa-miR-200b-3p` | 7,923 | 5,782 | 0.3126 | 0.2742 | 0.2260 | 0.3257 | 0.2286 | 0.1607 | 0.1224 | 0.1600 |
| `hsa-miR-215-5p` | 7,937 | 5,940 | 0.2788 | 0.2601 | 0.1173 | 0.2790 | 0.1137 | 0.0995 | 0.0374 | 0.1939 |

| Webb-6 WCR Comparison (B=9,999, Studentized CGM V3) | Delta r | p_WCR (r) | Delta rho | p_WCR (rho) | Delta R2 | p_WCR (R2) |
|---|---:|---:|---:|---:|---:|---:|
| GT vs. miRBind2-3UTR V4 [HeLa Full, G=7] | +0.0044 | 0.5872 | +0.0245 | 0.0110 | +0.0156 | 0.0577 |
| GT vs. miRBind2-3UTR V4 [HeLa UTR-Disj., G=7] | +0.0098 | 0.2521 | +0.0280 | 0.0092 | +0.0173 | 0.0319 |
| GT vs. miRBind2-3UTR V4 [HeLa TS-Aligned, G=7] | +0.0065 | 0.4000 | +0.0273 | 0.0080 | +0.0089 | 0.2096 |
| GT vs. TS 7/8 Wt. C++ [HeLa Matched TS-Al., G=7] | +0.0071 | 0.4328 | +0.0119 | 0.6492 | +0.0086 | 0.1142 |
| GT vs. scanMiR Centered [HeLa Full, G=7] | +0.0708 | 0.0243 | +0.0343 | 0.1648 | +1.1778 | 0.0054 |
| GT vs. scanMiR Centered [HeLa UTR-Disj., G=7] | +0.0745 | 0.0154 | +0.0386 | 0.1166 | +1.3143 | 0.0065 |
| GT vs. miRBind2-3UTR V4 [HEK293FT All-12, G=12] | +0.0153 | 0.1216 | +0.0323 | 0.2141 | +0.0320 | 0.0733 |
| GT vs. miRBind2-3UTR V4 [HEK293FT 10 Seed-Disj., G=10] | +0.0211 | 0.1393 | +0.0470 | 0.2238 | +0.0153 | 0.1781 |
| GT vs. miRBind2-3UTR V4 [HEK293FT 4-Axis Disj., G=10] | +0.0213 | 0.2740 | +0.0386 | 0.3315 | +0.0142 | 0.1598 |
| GT vs. TS 7/8 Wt. C++ [HEK293FT 10 Seed-Disj., G=10] | -0.0005 | 0.9666 | -0.0242 | 0.5201 | +0.0029 | 0.6825 |
| GT vs. TS 7/8 Wt. C++ [HEK293FT 4-Axis Disj., G=10] | -0.0039 | 0.7929 | -0.0306 | 0.3440 | -0.0006 | 0.9543 |
| GT vs. scanMiR Centered [HEK293FT 10 Seed-Disj., G=10] | +0.0381 | 0.0183 | -0.0361 | 0.2275 | +0.5874 | 0.0088 |
| GT vs. scanMiR Centered [HEK293FT 4-Axis Disj., G=10] | +0.0287 | 0.1149 | -0.0468 | 0.0607 | +0.6123 | 0.0090 |

### Table 8: Complete Balanced `miRBench v7` (`2.17M`, Panel A) & Complete Balanced `miRBench v5` (`DeepExoMir`, Panel B)
#### Panel A: Complete Balanced miRBench v7 4-Dataset APS, Calibration (ECE), Parameters & 1-Thread CPU Latency
| Model | Man. Leftout | Klim. Test | Man. Test | Man. Disj. | Hejret Test | Left. ECE | Klim. ECE | Active Params | CPU ms/pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MB-NoGraph LUPI (4-Seed Ens.) | 0.8796 | 0.8888 | 0.8812 | 0.8787 | 0.8818 | 0.0175 | 0.0322 | --- | --- |
| MB-NoGraph LUPI (Seed 42) | 0.8781 | 0.8819 | 0.8800 | 0.8775 | 0.8810 | 0.0186 | 0.0321 | 2,134,197 | 29.60 |
| MB-NoGraph Native (Seed 42) | 0.8789 | 0.8569 | 0.8783 | 0.8759 | 0.8809 | 0.0102 | --- | 2,134,197 | 29.60 |
| MB-DuplexOnly (Seed 42) | 0.8776 | 0.8880 | 0.8788 | 0.8763 | 0.8800 | 0.0161 | 0.0313 | 2,017,205 | 23.54 |
| v26-NoGraph LUPI (5-Seed Ens.) | 0.8711 | 0.8480 | 0.8622 | 0.8595 | 0.8633 | 0.0190 | 0.0410 | 10,670,985 | 106.91 |
| miRBind2 (Official v5, 147K) | 0.8745 | 0.8823 | 0.8746 | 0.8720 | 0.8825 | 0.0271 | 0.0345 | 147,249 | 2.84 |
| miRBind2 (v7-Retrained, 147K) | 0.8714 | 0.8883 | 0.8770 | 0.8745 | 0.8803 | 0.0229 | 0.0173 | 147,249 | 2.84 |
| miRBenchCNN | 0.8603 | 0.8730 | 0.8699 | 0.8672 | 0.8694 | 0.0344 | 0.0391 | --- | --- |
| TargetScanCNN (McGeary2019) | 0.8066 | 0.7873 | 0.8004 | 0.7981 | 0.7423 | 0.2522 | 0.2247 | --- | --- |
| InteractionAwareModel (Yang2024) | 0.6435 | 0.7020 | 0.7117 | 0.7091 | 0.7412 | 0.3204 | 0.2653 | --- | --- |
| TargetNet (Min2021) | 0.5959 | 0.5465 | 0.5762 | 0.5726 | 0.5533 | 0.1580 | 0.1396 | --- | --- |

#### Panel B: Complete 1:1 Balanced miRBench v5 vs. Full-Feature DeepExoMir & Literature Baselines
| Model | Klim v5 APS (N=954) | Klim v5 AUC | Hejret v5 APS (N=965) | Hejret v5 AUC | ManTest v5 APS (N=327,129) | ManTest v5 AUC |
|---|---:|---:|---:|---:|---:|---:|
| MB-NoGraph LUPI (4-Seed Ens., v7 train) | 0.8452 | 0.8309 | 0.8589 | 0.8483 | 0.8470 | 0.8216 |
| MB-NoGraph LUPI (Seed 42, v7 train) | 0.8396 | 0.8254 | 0.8610 | 0.8499 | 0.8460 | 0.8202 |
| MB-DuplexOnly (Seed 42, v7 train) | 0.8446 | 0.8309 | 0.8547 | 0.8447 | 0.8452 | 0.8189 |
| miRBind2 (Official v5, 147K) | 0.8629 | 0.8346 | 0.8550 | 0.8422 | 0.8508 | 0.8201 |
| miRBind2 (v7-Retrained, 147K) | 0.8535 | 0.8319 | 0.8496 | 0.8419 | 0.8427 | 0.8171 |
| miRBenchCNN (v5) | 0.8277 | 0.8085 | 0.8432 | 0.8335 | 0.8343 | 0.8069 |
| DeepExoMir-Lite (650M RiNALMo, v5 pooled*) | 0.8707 | 0.8484 | 0.8660 | 0.8556 | 0.8526 | 0.8301 |
| DeepExoMir v19 (Full RiNALMo+Struct., v5*) | 0.8679 | 0.8449 | 0.8484 | 0.8365 | 0.8482 | 0.8201 |
| DeepExoMir (No RNA-LM Ablation, v5*) | 0.8430 | 0.8155 | 0.8139 | 0.8039 | 0.8225 | 0.7958 |
| TargetScanCNN (McGeary2019) | 0.7447 | 0.7138 | 0.7110 | 0.6687 | 0.7735 | 0.7222 |
| InteractionAwareModel (Yang2024) | 0.6640 | 0.6388 | 0.7414 | 0.7510 | 0.6920 | 0.6713 |
| TargetNet (Min2021) | 0.5330 | 0.5128 | 0.5750 | 0.5754 | 0.5723 | 0.5560 |

### Table 9: Stage 2 9-Variant Ablations, 3kb Coverage, Zero-Seed OLS, HEK293FT, & Wall-Clock Latency
#### Part A: Stage 2 Aggregator & Input Representation Ablation (9 Variants, 3-Seed Ensembles)
| Variant | Params | Full r | Full R2 | Disj. r | Disj. R2 | Disj. AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Full GeoTarget-RNA-3UTR | 454,781 | 0.3110 | 0.0852 | 0.2980 | 0.0714 | 0.6145 |
| No Gated Additive Branch | 421,757 | 0.3102 | 0.0776 | 0.2976 | 0.0621 | 0.6137 |
| No Multi-Head Attention | 410,901 | 0.3056 | 0.0696 | 0.2931 | 0.0542 | 0.6131 |
| No Max-Pooling Branch | 434,109 | 0.3076 | 0.0775 | 0.2950 | 0.0639 | 0.6117 |
| No Local Conv1D (k=3,5) | 159,101 | 0.3053 | 0.0777 | 0.2902 | 0.0619 | 0.6128 |
| Gated Additive Only | 390,229 | 0.3062 | 0.0750 | 0.2935 | 0.0596 | 0.6137 |
| Multi-Head Attention Only | 401,085 | 0.3060 | 0.0731 | 0.2930 | 0.0575 | 0.6142 |
| No 10D Local Aux (256D Emb. Only) | 452,841 | 0.3038 | 0.0782 | 0.2897 | 0.0632 | 0.6126 |
| Random Stage-1 Weights (Untrained CNN) | 454,781 | 0.2853 | 0.0638 | 0.2710 | 0.0496 | 0.5902 |

#### Part B (Long-UTR >2kb) & Part C (Zero-Test-Seed Stage 1 -> Stage 2 Control)
| Regime | N | Pearson r | Spearman rho | R2 | RMSE | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Long UTRs (>2kb): GeoTarget-3UTR (2kb cap) | 17,353 | 0.2858 | 0.2433 | 0.0640 | 0.2194 | 0.6274 |
| Long UTRs (>2kb): GeoTarget-3UTR (3kb cap) | 17,353 | 0.3001 | 0.2564 | 0.0730 | 0.2184 | 0.6334 |
| Long UTRs (>2kb): miRBind2-3UTR V4 (3kb cap) | 17,353 | 0.2818 | 0.2140 | 0.0724 | 0.2184 | 0.6127 |
| Zero-Test-Seed Stage 1 -> Stage 2 (Full HeLa) | 54,920 | 0.3023 | 0.2145 | 0.0907 | 0.1949 | 0.6089 |
| Zero-Test-Seed Stage 1 -> Stage 2 (UTR-Disj.) | 33,446 | 0.2915 | 0.2075 | 0.0839 | 0.1976 | 0.6054 |

#### Part C (Cont.): Zero-Test-Seed OLS Calibration Mechanism
| Cohort / Model | mean(yhat) | SD(yhat) | OLS alpha | OLS beta | R2 Ret. (%) | SD Shrink (%) |
|---|---:|---:|---:|---:|---:|---:|
| Full HeLa: GeoTarget Std (3S) | -0.0174 | 0.0775 | 0.0138 | 0.8199 | 88.0 | 0.0 |
| Full HeLa: GeoTarget Zero-Seed (3S) | -0.0046 | 0.0588 | 0.0045 | 1.0505 | 99.3 | 24.1 |
| Full HeLa: miRBind2-3UTR V4 | -0.0077 | 0.0937 | 0.0048 | 0.6685 | 74.1 | -20.9 |
| UTR-Disj.: GeoTarget Std (3S) | -0.0188 | 0.0799 | 0.0158 | 0.7698 | 80.4 | 0.0 |
| UTR-Disj.: GeoTarget Zero-Seed (3S) | -0.0054 | 0.0599 | 0.0068 | 1.0041 | 98.7 | 25.0 |
| UTR-Disj.: miRBind2-3UTR V4 | -0.0084 | 0.0933 | 0.0067 | 0.6381 | 65.2 | -16.7 |

#### Part D: Cross-Cell-Type HEK293FT (GSE140218, 12 miRNAs x 1,934 Genes)
| HEK293FT Cohort / Model | N | Pearson r | Spearman rho | R2 | RMSE | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| All 12 miRNAs: GeoTarget-RNA-3UTR | 23,208 | 0.3625 | 0.2301 | 0.1266 | 0.1771 | 0.6270 |
| All 12 miRNAs: TargetScan 7/8 Wt. C++ | 23,208 | 0.3597 | 0.2268 | 0.1220 | 0.1776 | 0.5754 |
| All 12 miRNAs: miRBind2-3UTR V4 | 23,208 | 0.3472 | 0.1978 | 0.0946 | 0.1803 | 0.6099 |
| All 12 miRNAs: scanMiR (Centered log2) | 23,208 | 0.2993 | 0.2253 | -0.5944 | 0.2393 | 0.6195 |
| All 12 miRNAs: scanMiR (Raw log2) | 23,208 | 0.2253 | 0.1407 | -2.5082 | 0.3550 | 0.5897 |
| 10 Seed-Disjoint: GeoTarget-RNA-3UTR | 19,340 | 0.3415 | 0.1934 | 0.1109 | 0.1793 | 0.6093 |
| 10 Seed-Disjoint: TargetScan 7/8 Wt. C++ | 19,340 | 0.3420 | 0.2176 | 0.1080 | 0.1796 | 0.5717 |
| 10 Seed-Disjoint: miRBind2-3UTR V4 | 19,340 | 0.3204 | 0.1464 | 0.0956 | 0.1809 | 0.5880 |
| 10 Seed-Disjoint: scanMiR (Centered log2) | 19,340 | 0.3034 | 0.2295 | -0.4765 | 0.2311 | 0.6242 |
| 10 Seed-Disjoint: scanMiR (Raw log2) | 19,340 | 0.2348 | 0.1569 | -2.2612 | 0.3434 | 0.5981 |
| 4-Axis Seed+UTR Disj.: GeoTarget-RNA-3UTR | 7,250 | 0.2935 | 0.1629 | 0.0796 | 0.1953 | 0.5854 |
| 4-Axis Seed+UTR Disj.: TargetScan 7/8 Wt. C++ | 7,250 | 0.2974 | 0.1935 | 0.0802 | 0.1952 | 0.5606 |
| 4-Axis Seed+UTR Disj.: miRBind2-3UTR V4 | 7,250 | 0.2722 | 0.1243 | 0.0654 | 0.1968 | 0.5719 |
| 4-Axis Seed+UTR Disj.: scanMiR (Centered log2) | 7,250 | 0.2648 | 0.2098 | -0.5327 | 0.2520 | 0.6076 |
| 4-Axis Strict Seedless: GeoTarget-RNA-3UTR | 4,326 | 0.0551 | 0.0381 | -0.0052 | 0.1766 | 0.5187 |
| 4-Axis Strict Seedless: TargetScan 7/8 Wt. C++ | 4,326 | -0.0274 | 0.0007 | -0.0268 | 0.1785 | 0.5004 |
| 4-Axis Strict Seedless: miRBind2-3UTR V4 | 4,326 | 0.0018 | -0.0264 | -0.0181 | 0.1777 | 0.4985 |
| 4-Axis Strict Seedless: scanMiR (Centered log2) | 4,326 | 0.1020 | 0.1228 | -0.4595 | 0.2128 | 0.5663 |

#### Part E: Measured Stage 2 Full-UTR Wall-Clock Latency (ms/UTR)
| UTR Bracket | Mean Win | Non-Amort. Concat RNAfold (ms) | Amort. Target RNAfold Ref (ms) | GT NN 48-thr (ms) | GT Total 1-thr (ms) | MB2 V4 Total 1-thr (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 1kb UTR | 39.7 | 165.46 | 58.30 | 119.02 | 1449.02 | 75.24 |
| 2kb UTR | 78.4 | 328.95 | 115.27 | 158.47 | 2936.35 | 76.76 |
| 3kb UTR (2kb training cap) | 79.0 | 345.87 | 120.54 | 151.20 | 2987.18 | 66.52 |
| 3kb UTR (3kb inference cap) | 118.7 | 515.62 | 179.58 | 207.92 | 4408.71 | 114.84 |

*Note:* Scale-invariant Pearson $r^2$ for panel-centered `scanMiR 1.12.0` on HEK293FT is 0.0896 (All-12), 0.0921 (10 Seed-Disjoint), and 0.0701 (4-Axis Disjoint).

### Table 10: Architecture, Channel Specifications, Hyperparameters, & Dual Licensing
| Component | Specification |
|---|---|
| Cartesian Grid [19,50,26] | Target/miRNA one-hot (8), stem openness (1), WC/GC/AU/GU (4), thermo (1), up/dn stack (2), seed/supp/pos (3), Dropout2d(0.18) |
| Skewed Locus Grid [22,75,26] | Antiparallel shear k=i+j: one-hot (8), open (1), WC/GC/AU/GU (4), thermo & acc-thermo (2), contig stack (1), target/miRNA bulge (2), seed/supp/pos (3), valid mask (1, added in v5 over 21-ch v4) |
| Bounded FiLM & Tri-Level LUPI | d_mod = d*(1+0.2*tanh(gamma))+0.2*beta; unnormalized weights (sum 1.10): 0.45*BCE + 0.25*KD_prob(T=2) + 0.10*KD_mse + 0.15*(1-cos+0.25*MSE) + 0.15*SmoothL1 |
| Stage 1 Schedule | 4 epochs, AdamW lr=1e-3, wd=1e-4, cosine eta_min=1e-5, bs=512, EMA=0.996, dropout=0.25; v7-retrained miRBind2 (147,249 params, Adam lr=1e-3, bs=256, Ep 12 val_AUPRC 0.8765) |
| Stage 2 Schedule | 50-nt windows stride 25 (<=2kb or <=3kb; split-end 1.5kb+1.5kb for >3kb UTRs), 256D + 10D local + 4D global; 20 ep, AdamW lr=5e-4, 3 seeds (42-44) |
| Baselines & Licensing | miRBind2-3UTR V4 (206,153 params); Bioconductor scanMiR 1.12.0 (3' UTR-only, native log2); MIT PyTorch code/weights vs. external ViennaRNA custom license (commercial product use requires ViennaRNA author permission) |
