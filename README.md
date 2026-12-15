# GeoTarget-RNA

**Dissecting Sequence, Structural, Foundation-Model, and Biophysical Inductive Biases from AGO2 Duplex Binding to Full-Length 3' UTR Repression**

[![License: MIT](https://img.shields.io/badge/Code%20%26%20Weights-MIT-blue.svg)](LICENSE)
[![E2E Verification](https://img.shields.io/badge/E2E%20Audit-13%2F13%20PASS-brightgreen.svg)](tests_e2e_unified/)
[![Provenance](https://img.shields.io/badge/Verified%20Claims-1%2C191-blue.svg)](deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv)

This repository contains the clean-room source code, deterministic evaluation pipelines, verified metric artifacts, end-to-end verification suite, compiled manuscript, and peer-review response for **GeoTarget-RNA**.

---

## Key Results (Verified Against Raw Evaluation Artifacts)

### Stage 1 — AGO2 Duplex Binding (`miRBench v7`, 2.17M 2D Block-Disjoint Training)
| Model | Active Params | Manakov Leftout APS | Klimentova Test APS | Manakov Test APS | Hejret Test APS | 1-Thread CPU (ms/pair) |
|---|---:|---:|---:|---:|---:|---:|
| **MB-NoGraph LUPI (4-Seed Ens.)** | 2,134,197 × 4 | **0.8796** | **0.8888** | **0.8812** | **0.8818** | — |
| **MB-NoGraph LUPI (Seed 42)** | 2,134,197 | **0.8781** | **0.8819** | **0.8800** | **0.8810** | 29.60 |
| **MB-DuplexOnly (Seed 42)** | 2,017,205 | **0.8776** | **0.8880** | **0.8788** | **0.8800** | **23.54** |
| miRBind2 (Official v5, 147K) | 147,249 | 0.8745 | 0.8823 | 0.8746 | 0.8825 | 2.84 |
| miRBind2 (Exact v7-Retrained, 147K) | 147,249 | 0.8714 | 0.8883 | 0.8770 | 0.8803 | 2.84 |

- All three 2.17M models (`MB-NoGraph 4S`, `MB-NoGraph S42`, and FiLM-free `MB-DuplexOnly`) significantly outperform exact `v7`-retrained `miRBind2` on unseen-miRNA `Manakov2022_leftout` ($N = 20{,}054$; family $p_{\text{Holm}} = 0.0020$, joint $m = 23$ $p_{\text{Holm}} = 0.0115$), driven by non-canonical duplex binding (`0.6620` vs. `0.6483` v5 / `0.6435` v7).
- FiLM-free **`MB-DuplexOnly`** (`2.02M` params, `23.54 ms/pair`) leads single-seed `MB-NoGraph S42` by `+0.0061` on cross-lab `Klimentova2022_test` and `+0.0014` in 4-set Macro APS while eliminating 6D `RNAduplexfold` overhead.

### Stage 2 — Full-Length 3' UTR mRNA Repression (`GeoTarget-RNA-3UTR`, 454,781 Trainable Params)
- **Blind `McGeary2019` HeLa ($N = 54{,}920$, 7 unseen miRNAs):** Hybrid pretrained-embedding + 10D/4D biophysical aggregator reaches $r = 0.3110$ ($\rho = 0.2222$, $R^2 = 0.0852$; 3kb cap $r = 0.3163$, $R^2 = 0.0886$) vs. `miRBind2-3UTR V4` ($r = 0.3066$, $\rho = 0.1977$, $R^2 = 0.0696$; Webb-6 WCR $B = 9{,}999$ Pearson-$r$ parity $p = 0.5872$, significant HeLa $\rho$ $p = 0.0110$) and verified Bioconductor `scanMiR 1.12.0` (panel-centered $r = 0.2402$, $p = 0.0243$).
- **Strictly RefSeq+3'UTR-Disjoint HeLa ($N = 33{,}446$, removing 39.10% `Agarwal2015`-overlapping rows):** $r = 0.2980$, $\rho = 0.2159$, $R^2 = 0.0714$ vs. `miRBind2-3UTR V4` $r = 0.2882$, $R^2 = 0.0541$ (Webb-6 WCR $\rho$ $p = 0.0092$, $R^2$ $p = 0.0319$; Pearson-$r$ parity $p = 0.2521$).
- **Cross-Cell-Type `GSE140218` HEK293FT ($N = 23{,}208$, 12 miRNAs × 1,934 genes, zero retraining):** $r = 0.3625$, $R^2 = 0.1266$ — statistical parity with official `TargetScan 7/8 Weighted Context++` ($r = 0.3597$ All-12; $0.3420$ 10-Seed-Disjoint, $p_{\text{WCR}} = 0.9666$; $0.2974$ 4-Axis Disjoint) and non-significant margin over `miRBind2-3UTR V4` ($r = 0.3472$, $R^2 = 0.0946$), while `scanMiR 1.12.0` leads HEK293FT 10-Seed-Disjoint Spearman $\rho$ (`0.2295` vs. `0.1934`).

---

## Repository Structure

```text
.
├── deliverables_unified/
│   ├── paper/main.pdf                 # Compiled 15-page two-column journal manuscript
│   ├── thesis/main.pdf                # Compiled 27-page doctoral monograph
│   ├── figures/                       # Publication figures (fig1..fig5, PDF & 300-DPI PNG)
│   ├── tables/                        # Programmatically generated LaTeX tables (tab1..tab10)
│   ├── blueprint/                     # PAPER_BLUEPRINT.md & 1,191-row EVIDENCE_PROVENANCE_MATRIX.csv
│   ├── audit/                         # Verified BibTeX (58 primary-source entries) & audit reports
│   ├── rebuttal/PEER_REVIEW_RESPONSE.md  # Consolidated Rounds 1–4 point-by-point response
│   └── build_deliverables.py          # Single-source deterministic figure/table/PDF generator
├── unified_cleanroom/                 # Clean-room Stage 1 (NoGraph/DuplexOnly) & Stage 2 (3UTR) package
├── mirbench_scale_experiment/         # 2.17M miRBench v7 training, exact v7 miRBind2 retraining, & balanced v5 eval
├── peer_review_revisions/             # Bioconductor scanMiR 1.12.0, TargetScan 8.0 HEK293FT, Webb-6 WCR, & v26 shortcut audits
├── tests_e2e_unified/                 # 4-tier strict end-to-end verification suite (13/13 PASS)
├── LICENSE                            # MIT License + external ViennaRNA runtime license notice
└── requirements.txt                   # Python dependencies
```

---

## Pretrained Model Weights (`v1.0.0` Release)

Compact trained PyTorch checkpoints (MIT-licensed, `~1.8–8.4 MB` each) are hosted as assets on the **[`v1.0.0` GitHub Release](https://github.com/reogine/GeoTarget-RNA-Clean/releases/tag/v1.0.0)** together with `SHA256SUMS.txt`:
- **Stage 1 (`miRBench v7`, 2.17M):** `duplex_only_seed42.pt` (`MB-DuplexOnly`), `mirbench_nograph_student_lupi_6d_seed{42,44,45,46}.pt` (`MB-NoGraph` 4-seed ensemble), `mirbind2_v7_retrained_seed42.pt` (exact `v7`-retrained 147K `miRBind2`)
- **Stage 1 (`v26` clean-room, frozen by Stage 2):** `nograph_student_lupi_6d_seed42.pt`, `duplex_only_seed42.pt`
- **Stage 2 (`GeoTarget-RNA-3UTR`, 3-seed ensemble):** `geotarget_3utr_seed{42,43,44}.pt`

## External Public Datasets (Not Bundled)
Raw multi-gigabyte benchmark datasets are fetched from their official archival sources:
- **miRBench v7 (2.17M):** Zenodo `10.5281/zenodo.20540907` & pretrained baselines Zenodo `10.5281/zenodo.20612339`
- **miRBench v5 (Balanced):** Zenodo `10.5281/zenodo.14501607`
- **HeLa & HEK293FT 3' UTR Repression:** `Agarwal2015` (TargetScan 7), `McGeary2019` HeLa RNA-seq, and `GSE140218` HEK293FT
- **TargetScan 8.0 Human Predictions:** `Summary_Counts.all_predictions.txt.zip` (`targetscan.org`)
- **Bioconductor `scanMiR`:** `scanMiR 1.12.0` + `scanMiRData 1.12.0` (`R 4.4.2`)

## Dual Licensing Disclosure
Standalone **GeoTarget-RNA** PyTorch source code and trained weights are released under the **MIT License** with zero language-model dependencies. End-to-end deployment invokes the external **ViennaRNA Package** (`RNAfold` / `RNAduplexfold`), which carries ViennaRNA's custom no-fee/author-contact license requiring separate permission from the ViennaRNA authors for commercial product distribution.
