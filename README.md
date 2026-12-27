# Cross-Sortie Exposure and Auxiliary Supervision in Satellite-to-Thermal Infrared Retrieval

Code, evaluation adapters, offline quantitative verification scripts, and audited numerical ledgers for:

> **Cross-Sortie Exposure and Auxiliary Supervision in Satellite-to-Thermal Infrared Retrieval: A Controlled Multi-Seed Study**  
> *Prepared for IEEE Transactions on Geoscience and Remote Sensing (IEEE TGRS)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

Under a fixed ConvNeXt-Base training budget (40 epochs, 1,520 updates, $B=8$, 65,536 whole-loss scaling), we conduct **23 audited training runs across 13 intervention configurations spanning seeds 42--44** (21 externally scored: 19 core runs + 2 seed-43 factorial runs; historical seed-42 FDA/Exposure weights were not archived) over four progressively stricter complete-gallery tiers:

| Tier | Evaluation Split (Region) | Queries | Gallery TIR | Positives | Exact Byte Overlap Audit |
|---|---|---:|---:|---:|---|
| 1 | FastSearch `gs-fly2-ir` native (Gansu) | 33 | 850 | 69 | **69 held-out positives + 781 training-partition distractors (91.88%)**; 0 byte overlap between train IR and held-out positives or validation satellite queries |
| 2 | FastSearch `gs-fly1-ir` exposed (Gansu) | 54 (43 absent) | 1,974 | 153 | 0 positive IR overlap; 44 exposed FLY1 IR views act strictly as distractors |
| 3 | FastSearch `gs-fly3-ir` unexposed (Gansu) | 130 (115 absent / 112 strict) | 493 | 493 | 0 train/exposure TIR overlap; 15 train / 1 FLY2-val / 4 FLY1-val satellite overlaps excluded in strict 112-query subset |
| 4 | External `IR-VL328` (Jiangsu, pinned commit `41c6011d`) | 128 | 18,480 | 7,040 | **0 exact byte overlap across all 24,217 FastSearch images (FLY1+FLY2+FLY3)**; 0 63-bit DCT near-duplicates ($\le 4$ Hamming, FLY1+FLY2 20,874 images) |

### Key Audited Findings

1. **Cross-sortie exposure, gallery distractor mechanism, and objective-by-exposure interaction:**
   - Inside `DAC+FDA`, substituting 44 fixed FLY1 TIR views lifts Tier-2 FLY1 mAP by **+7.11 pp** (three-seed mean) and unexposed Tier-3 FLY3 by **+2.17 pp** (two-seed mean; positive over FDA on the strict 112-query subset in both seeds) while reducing native FLY2 validation-selected mAP by **−3.25 pp**.
   - On the 850-image FLY2 gallery, **100.0% of all Top-1 errors across all five seed-43 arms** stem from the 781 training-partition distractors; removing them flips `Exposure − FDA` from **−3.77 pp** (850 gallery) to **+1.54 pp** (69 val-only gallery), crossing over between $G=69$ and $G=300$ across 200 stratified draws.
   - Inside pure symmetric InfoNCE (`Sample4Geo+FDA`, s43), the identical exposure schedule **reverses direction** on FLY1 (**−2.98 pp** all / **−5.35 pp** absent) and FLY3 (**−0.81 pp**) while lifting FLY2 (**+3.99 pp**) and IR-VL328 (**+2.30 pp**), yielding large exploratory objective-by-exposure double-difference interactions ($I = +7.77\pp$ FLY2, $-8.54\pp$ FLY1, $-3.34\pp$ FLY3, $+2.20\pp$ IR-VL328).
2. **DSA masking gate failure vs. fixed-e40 nuance:**
   - Source-conditioned `DSA-Mask` fails the prespecified joint native-plus-target gate in all three seeds despite small directionally consistent fixed-e40 FLY2 gains (**+0.52 pp** mean: `+0.77`, `+0.65`, `+0.14 pp`) over unmasked `Exposure`, and trails count-matched `Random-Mask` on FLY2 (`+1.46 pp`) and external IR-VL328 (`+0.51 pp`, 94/34 AP wins).
3. **Auxiliary supervision inversion & Seed-43 $2\times 2$ factorial decomposition:**
   - Disabling both auxiliary losses (`Sample4Geo` vs. `DAC`) lowers native FLY2 selected mAP by **−9.33 pp** (full-precision two-seed mean) while lifting external IR-VL328 mAP by **+4.05 pp** (80/48 and 87/41 AP wins).
   - Our complete seed-43 $2\times 2$ factorial matrix (`Sample4Geo`, `CSC-Only`, `DSA-Only`, `Strong DAC`) isolates a distinct split under the evaluated schedule: **dense spatial alignment (DSA, $\lambda=0.6$)** exhibits negative marginal mAP effects across all three non-native tiers (**−5.06 pp** FLY1 with strong CSC$\times$DSA interaction **−5.02 pp**; **−3.27 pp** FLY3, LOO `[−3.51, −2.87]`; **−3.24 pp** IR-VL328, LOO `[−3.44, −2.76]`), whereas **scene classification (CSC, $\lambda=0.1$)** incurs a substantially smaller external mAP penalty (**−0.57 pp**, LOO `[−0.85, −0.45]`) while causing a larger external Top-1 drop (**−14.06 pp** marginal R@1; −15.63 pp without DSA and −12.50 pp with DSA).
4. **Training-free empirical compromise at equal-weight $\alpha = 0.50$:**
   - **Offline descriptor cosine score fusion (`DAC + Sample4Geo`, $\alpha=0.50$, 2× encoder evaluations)** provides a favorable empirical compromise across both seeds: s43 reaches **71.76%** FLY2 (`−2.87 pp` vs. DAC, `+9.25 pp` vs. S4G), **32.86%** FLY1, **15.49%** FLY3, and **11.94%** IR-VL328 (`+3.82 pp` vs. DAC, `+0.01 pp` vs. S4G); s44 reaches **79.54%** FLY2 (`−0.45 pp` vs. DAC, LOO crosses zero), **32.13%** FLY1, **13.88%** FLY3, and **10.69%** IR-VL328 (`+4.17 pp` vs. DAC, `−0.12 pp` vs. S4G; R@1 53.91%, R@5 81.25%, R@10 85.94%).
   - **Single-model linear weight interpolation ($\alpha=0.50$, 1× encoder evaluation)** offers a zero-extra-encoding-cost intermediate compromise and exceeds both endpoints on FLY2 for `FDA ↔ Exposure` (**78.17%**, `+2.82 / +1.70 pp`) and across all four tiers for `Sample4Geo ↔ Sample4Geo+Exposure` (68.36 / 33.72 / 16.38 / 12.62%, IR-VL328 `+0.69 pp` vs. $A$, LOO `[+0.52, +0.82]`).

---

## Three Explicit Reproducibility Tiers

To avoid ambiguity, this repository distinguishes three concrete reproducibility levels:

| Level | Scope | Requirements | Status |
|---|---|---|---|
| **Tier A: Offline Audit & Quantitative Reproduction** | Release SHA-256 verification, strict assertions & CSV export for audited tables (Tables IV–XII), and regeneration of all 5 quantitative vector figures (Figs. 1 & 3–6) | Python 3.10+, `numpy`, `matplotlib` (CPU-only; no NPU, raw images, or `.pth` weights) | **Fully executable out of the box** |
| **Tier B: Local Rescoring** | Re-scoring frozen checkpoints on FastSearch / IR-VL328 | FastSearch dataset (from organizers) + IR-VL328 (`41c6011d`) + trained `.pth` weights + upstream DAC model (`Apache-2.0`) | Reference adapters & utilities provided (`src/evaluation/`) |
| **Tier C: Full Retraining** | End-to-end 40-epoch retraining of all 23 runs | Single Huawei Ascend 910ProB NPU (`PyTorch 2.6 + torch-npu`), FastSearch `gs-fly2-ir`/`gs-fly1-ir`, upstream DAC (`Apache-2.0`) | Reference frozen trainers & control drivers provided (`src/core/`, `src/controls/`) |

### Quickstart (Tier A — CPU-Only Offline Verification & Figure Reproduction)

```bash
pip install numpy matplotlib

# 1. Verify release SHA-256 checksums, Python AST syntax, and structural privacy hygiene (scans itself too)
python scripts/verify_release.py

# 2. Strictly recompute and assert Tables IV-XII numbers + per-query LOO spans (optional CSV export)
python scripts/reproduce_tables.py --export-dir build/tables

# 3. Regenerate all 5 quantitative vector figures (Figs. 1 and 3-6) without touching tracked files
python scripts/reproduce_figures.py --output-dir build/figures
```

*Note on Figs. 2 and 7:* Both photographic figures display raw FastSearch satellite/thermal image tiles, which are not redistributed in this repository pending dataset redistribution clearance; quantitative metadata for Fig. 7 are provided in `results/audits/qualitative_cases_meta.json`.

---

## Repository Structure

```text
cross-sortie-thermal-retrieval/
├── scripts/
│   ├── verify_release.py                  # Release checksum, AST, and self-inclusive structural privacy audit
│   ├── reproduce_tables.py                # Strict offline assertions & CSV export for audited tables
│   └── reproduce_figures.py               # Offline regeneration of Figs. 1 and 3-6 into build/figures/
├── figures/
│   ├── build_cross_sortie_protocol.py     # Fig. 1: Four-tier design & 2x2 matrix diagram
│   ├── build_cross_tier_trajectories.py   # Fig. 3: Seed-43 trajectories + FLY2 distractor crossover
│   ├── build_same_sortie_figure.py        # Fig. 4: Matched 22-anchor disentanglement forest plot
│   ├── build_multiseed_and_inversion.py   # Fig. 5: All 21 externally scored runs & multi-seed audit
│   └── build_factorial_and_fusion.py      # Fig. 6: 2x2 CSC/DSA main effects (with LOO) & Pareto curves
├── results/
│   ├── manifests/release_sha256.json      # Release SHA-256 checksums + pre-sanitization provenance mapping
│   ├── metrics/                           # Audited 4-tier summaries, 2x2 factorial, interp/fusion
│   ├── audits/                            # Overlap audits (24,217 imgs), FLY2 distractors, s42_mask APs
│   └── references/                        # Verified bibliographic metadata
├── src/
│   ├── core/                              # Frozen DAC/FDA trainer, scaled backward, DSA masking
│   ├── controls/                          # Multi-seed, 22-anchor, Random-Mask, S4G, 2x2 factorial driver
│   ├── evaluation/                        # Complete-gallery evaluators, overlap audits, interp/fusion utils
│   └── analysis/                          # Paired LOO sensitivity utilities
└── requirements.txt
```

---

## Hardware, Upstream Attribution, and Provenance Hashing

- **Tested training environment:** Single Huawei Ascend 910ProB NPU (16 CPU cores, 64 GB RAM, Ubuntu 20.04, Python 3.10, PyTorch 2.6 with `torch-npu`). Training scripts import `torch_npu` directly and **have not been tested on NVIDIA CUDA GPUs**.
- **Upstream DAC codebase:** Full retraining requires the ConvNeXt-Base model, CSC multi-branch head, and symmetric InfoNCE implementation from [DAC](https://github.com/Pxia2000/DAC) (Apache-2.0 License, Xia et al., *IEEE TCSVT* 2024). Obtain the upstream DAC repository separately and preserve its Apache-2.0 license notices.
- **Datasets:** FastSearch (`gs-fly1-ir`, `gs-fly2-ir`, `gs-fly3-ir`) is not redistributed here. IR-VL328 (Apache-2.0, Hugging Face commit `41c6011d678c8acd1d592dc1f63c148cd8a24ca5`) can be audited against `results/audits/irvl328_manifest_audit.json`.
- **Dual provenance vs. release hashing:** Original server JSON outputs contained absolute paths redacted prior to public release. `results/manifests/release_sha256.json` stores the verified `release_sha256` of every public JSON alongside the recorded `original_provenance_sha256` where directly mapped (`verify_release.py` verifies `release_sha256` locally; `src/evaluation/evaluate_external.py` accepts both hashes and logs both `input_summary_sha256` and `archived_seed43_summary_sha256`).

## License

Code authored in this repository is released under the [MIT License](LICENSE). Third-party upstream components (DAC, IR-VL328) remain subject to their respective Apache-2.0 licenses.
