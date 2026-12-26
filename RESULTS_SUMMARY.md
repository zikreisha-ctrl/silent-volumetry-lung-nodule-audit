# Empirical Results Summary

**Project:** Silent Volumetry Failure and Asymmetric Confidence Inversion in High-Dice Lung Nodule Segmentation  
**Data & Provenance:** Every number below is traced directly to real 5-fold out-of-fold experiment CSVs generated from public LIDC-IDRI 3D CT scans (`results/cohort_manifest.csv`, `results/cv_folds.csv`, `results/master_audit_dice.csv`, `results/master_audit_dice_bce.csv`, `results/calibration_curves_source.csv`, `results/stats_cluster_bootstrap.csv`, `results/stats_hypothesis_tests.csv`, `results/stats_failure_detection.csv`, and `results/figure4_roc_source.csv`). Zero synthetic, pooled-arm, or placeholder values are used.

---

## 1. Cohort & 5-Fold Cross-Validation Setup
- **Source:** Curated public LIDC-IDRI nodule-slab release (`tirandazdylan/lidc-nodule-slabs`, CC BY 3.0; verbatim IDC v24 DICOM slices + TCIA `LIDC-XML-only.zip` radiologist contours, with consistent inclusion/exclusion polygon radius `LIDC_POLYGON_CONTAINS_RADIUS = 0.0`).
- **Footprint:** `1.0397 GiB` (`1,116,404,883` B) compressed download (`<= 15 GB` cap); `1.0699 GiB` total on-disk footprint (`<= 40 GB` cap).
- **Consensus Rule:** Multi-radiologist 50% voxel consensus (`votes >= ceil(0.5 * K)`) strictly across nodule groups annotated by `K >= 3` distinct LIDC radiologists (`K=3`: `100`, `K=4`: `189`; single-reader `K=1` [`45`] and `K=2` [`28`] groups excluded).
- **Final Cohort:** **`n = 289` consensus nodules** across **`146` unique patients** and 4 CT vendors (GE `91`, Philips `74`, Toshiba `64`, Siemens `60`):
  - Size bins (real physical equivalent spherical diameter): `<6mm`: `93`, `6-10mm`: `115`, `>10mm`: `81`.
  - Real DICOM voxel spacing ranges: in-plane `0.496–0.898 mm` (median `0.672 mm`), through-plane `0.450–3.000 mm` (median `1.250 mm`).
- **5-Fold Patient-Level Stratified Cross-Validation (`results/cv_folds.csv`, `seed = 42`, zero patient leakage verified):**
  - Rotating `3 train / 1 val / 1 test` design: checkpoint selection uses strictly each fold's inner `val` split, and every one of the `289` nodules (`146` patients) receives a strictly **out-of-fold** `test` prediction in exactly 1 fold (eliminating `val + test` mixing):
    - Fold `0`: `60` OOF `test` nodules (`30` patients: `19 <6mm`, `25 6-10mm`, `16 >10mm`)
    - Fold `1`: `58` OOF `test` nodules (`29` patients: `13 <6mm`, `25 6-10mm`, `20 >10mm`)
    - Fold `2`: `54` OOF `test` nodules (`29` patients: `16 <6mm`, `24 6-10mm`, `14 >10mm`)
    - Fold `3`: `71` OOF `test` nodules (`29` patients: `32 <6mm`, `23 6-10mm`, `16 >10mm`)
    - Fold `4`: `46` OOF `test` nodules (`29` patients: `13 <6mm`, `18 6-10mm`, `15 >10mm`)
- **Controlled Two-Arm Training (Google Colab `NVIDIA L4` GPU, `22.0 GB` VRAM, CUDA `13.0`; peak training VRAM `1.33 GB`):** Identical `LightweightUNet3D` (`789,553` parameters, `Dropout3d p=0.15`, unified `(48, 64, 64)` working grid at `0.75 mm` isotropic spacing covering `100%` of cohort physical extents, 4-channel CoordConv `[HU, z, y, x]`, training-only 3D shift/flip/90°-rotation/HU jitter augmentation, `40` epochs/fold, `AdamW`, cosine schedule, `fold_seed = 42 + 1000 * fold`), differing strictly in loss function: Pure Soft Dice (`dice`) vs. `0.5*Dice + 0.5*BCE` (`dice_bce`). All predictions were resampled back to each nodule's exact native DICOM grid prior to audit.
- **Uncertainty & Statistical Rigor:** All 95% confidence intervals use patient-level cluster bootstrap (`B = 2,000`, `seed = 42`, `146` patient clusters). Cross-arm comparisons use paired Wilcoxon signed-rank tests and paired patient-cluster bootstrap 95% CIs (`n = 289` paired nodules). Zero cross-arm pooling is used anywhere.

---

## 2. Finding 1 — High-Dice Silent Volumetry Failure (#4)
*Source: `results/master_audit_dice.csv`, `results/master_audit_dice_bce.csv`, `results/stats_cluster_bootstrap.csv`, `results/stats_hypothesis_tests.csv`, `figures/fig1_dice_vs_signed_volume_error.png`.*

| Metric (Strictly Out-of-Fold `n = 289`, 146 Patients) | Pure Dice (`dice`) | Dice + BCE (`dice_bce`) | Paired Cross-Arm (`dice - dice_bce`) |
|---|---:|---:|---:|
| Mean 3D Native Dice (95% CI) | `0.7595` (`0.7420–0.7767`) | `0.7457` (`0.7245–0.7676`) | `+0.0138` (`+0.0029` to `+0.0259`), **`p = 0.0049`** |
| Median 3D Native Dice (95% CI) | `0.7881` (`0.7724–0.8069`) | `0.7861` (`0.7623–0.8010`) | `median diff +0.0064`, **`p = 0.0049`** |
| Mean Signed Volume Error % (95% CI) | `+14.96%` (`+7.92%` to `+22.39%`) | `+19.22%` (`+10.32%` to `+29.09%`) | `-4.26%` (`-9.55%` to `+0.91%`), `p = 0.2446` |
| Mean Absolute Volume Error % (95% CI) | `38.23%` (`32.65%–44.58%`) | `42.20%` (`34.97%–50.58%`) | `-3.97%` (`-7.78%` to `-0.02%`), `p = 0.1351` |
| Nodules Passing `Dice >= 0.90` | `12 / 289` (`4.2%`, `2.1%–6.6%`) | `18 / 289` (`6.2%`, `3.6%–9.0%`) | — |
| Silent Failure `>15%` among `Dice >= 0.90` | **`0 / 12` (`0.0%`)** | **`2 / 18` (`11.1%`, `0.0%–27.8%`)** | — |
| Silent Failure `>25%` among `Dice >= 0.90` | **`0 / 12` (`0.0%`)** | **`0 / 18` (`0.0%`)** | — |
| High-Dice Sensitivity Band `Dice >= 0.85` | `77 / 289` (`26.6%`) | `66 / 289` (`22.8%`) | — |
| Silent Failure `>15%` among `Dice >= 0.85` | **`27 / 77` (`35.1%`)** | **`18 / 66` (`27.3%`)** | — |
| All OOF Nodules Exceeding `±15%` / `±25%` | `205 / 289` (`70.9%`) / `152 / 289` (`52.6%`) | `196 / 289` (`67.8%`) / `148 / 289` (`51.2%`) | — |

**Key Geometric & Empirical Insights:**
1. **Confirmed `Dice >= 0.90` Silent Volumetry Failures (`>15%`):** Expanding from the prior single-split run to 5-fold OOF (`n = 289`) populated `12` (`dice`) and `18` (`dice_bce`) strict `Dice >= 0.90` cases, revealing **`2 / 18` (`11.1%`)** strict `Dice >= 0.90` silent volumetry failures exceeding `±15%` in `dice_bce`:
   - `LIDC-IDRI-0961_S645078_N03` (Fold `0`, `6-10mm`): `Dice = 0.9004`, `GT = 209.2 mm³` vs `Pred = 240.8 mm³` (**`+15.08%`** error).
   - `LIDC-IDRI-0546_S417281_N01` (Fold `1`, `>10mm`): `Dice = 0.9003`, `GT = 3898.7 mm³` vs `Pred = 3247.6 mm³` (**`-16.70%`** error, missing `651.1 mm³`).
2. **Exact Mathematical Bound on `±25%` at `Dice >= 0.90`:** For any binary segmentation with relative volume error $e = (V_{\text{pred}} - V_{\text{gt}}) / V_{\text{gt}}$, one-sided over-segmentation achieves $\text{Dice} = 2/(2+e)$ and under-segmentation achieves $\text{Dice} = 2(1+e)/(2+e)$. Thus $\text{Dice} \ge 0.90$ strictly bounds relative volume error to **`[-18.18%, +22.22%]`**, making `±25%` errors mathematically impossible (`0 / 12` and `0 / 18` exceeding `±25%`, as required) while `±15%` silent failures remain achievable.
3. **High-Dice Sensitivity Band (`Dice >= 0.85`):** Roughly one-third of high-overlap segmentations still breach clinical `±15%` volumetry repeatability: **`35.1%` (`27 / 77`)** under Pure Dice and **`27.3%` (`18 / 66`)** under Dice+BCE.
4. **Size-Stratified Vulnerability (Mann-Whitney U, `<6mm` `n = 93` vs `>10mm` `n = 81`):** Small `<6mm` nodules suffer more than double the median absolute physical volume error of `>10mm` nodules (`48.89%` vs `21.77%`, **`p = 4.32e-5`** in `dice`; `44.17%` vs `20.93%`, **`p = 2.78e-7`** in `dice_bce`) and substantially lower median Dice (`0.7339` vs `0.8248`, `p = 3.15e-7`; `0.7210` vs `0.8364`, `p = 1.25e-8`).

---

## 3. Finding 2 — Non-Tautological Predicted-Class Error Confidence & Boundary Calibration Collapse (#1)
*Source: `results/master_audit_dice.csv`, `results/master_audit_dice_bce.csv`, `results/stats_cluster_bootstrap.csv`, `results/stats_hypothesis_tests.csv`, `results/calibration_curves_source.csv`, `figures/fig2_fp_fn_confidence_and_ece_gap.png`, `figures/fig3_boundary_stratified_calibration.png`.*

| Metric (Strictly Out-of-Fold `n = 289`) | Pure Dice (`dice`) | Dice + BCE (`dice_bce`) | Paired Cross-Arm (`dice - dice_bce`) |
|---|---:|---:|---:|
| Global ECE — Mean (95% CI) | `0.00286` (`0.00237–0.00340`) | `0.00300` (`0.00253–0.00354`) | `-0.00014` (`-0.00030` to `+0.00002`), `p = 0.1721` |
| 5 mm Foreground-ROI ECE — Mean (95% CI) | **`0.03750`** (`0.03251–0.04319`) | **`0.03861`** (`0.03336–0.04441`) | `-0.00110` (`-0.00319` to `+0.00087`), `p = 0.5086` |
| Foreground vs Global ECE Inflation (Wilcoxon) | **13.1×** (**`p = 3.83e-49`**) | **12.9×** (**`p = 3.83e-49`**) | — |
| `0–1 mm` Boundary ECE — Mean (95% CI) | **`0.21200`** (`0.19846–0.22612`) | **`0.21042`** (`0.19747–0.22375`) | `+0.00158` (`-0.00581` to `+0.00886`), `p = 0.5206` |
| `1–2 mm` Near-Boundary ECE — Mean (95% CI) | `0.06554` (`0.05585–0.07568`) | `0.07036` (`0.06044–0.08023`) | — |
| `2–5 mm` Perilesional ECE — Mean (95% CI) | `0.01131` (`0.00803–0.01554`) | `0.01302` (`0.00947–0.01744`) | — |
| `>5 mm` Far-Background ECE — Mean (95% CI) | `0.00018` (`0.00011–0.00025`) | `0.00024` (`0.00017–0.00033`) | — |
| FP Peak Error Conf `P(fg)` in `[0.5, 1.0]` — Mean (Median) | **`0.9645`** (`1.0000`) | **`0.9563`** (`0.9971`) | `+0.0068` (`-0.0039` to `+0.0187`), **`p = 5.57e-5`** |
| FN Peak Error Conf `1 - P(fg)` in `[0.5, 1.0]` — Mean (Median) | **`0.9463`** (`0.9998`) | **`0.9474`** (`0.9993`) | `+0.0024` (`-0.0073` to `+0.0120`), **`p = 5.90e-4`** |
| Within-Nodule `FP - FN` Peak Error Conf Gap (Wilcoxon) | `+0.0189` (`-0.0001` to `+0.0383`, `n=268`, `p = 0.0311`) | `+0.0078` (`-0.0150` to `+0.0290`, `n=267`, `p = 0.7644`) | `+0.0049` (`-0.0107` to `+0.0221`), `p = 0.0585` |
| Within-Nodule `FP - FN` Mean Error Conf Gap (Wilcoxon) | **`-0.0237`** (`-0.0380` to `-0.0097`, `n=268`, **`p = 2.03e-4`**) | **`-0.0201`** (`-0.0348` to `-0.0051`, `n=267`, **`p = 8.08e-4`**) | `-0.0077` (`-0.0199` to `+0.0048`), `p = 0.5039` |
| Whole-Lesion Missed (`dice < 0.10`) Peak FG Prob | `0 / 289` (`NA`) | `2 / 289`, mean `0.3590` (`0.1482`, `0.5698`) | — |
| `±2 mm` Boundary-Shell Entropy (Median, nats) | **`0.1496`** | `0.1645` | **`-0.0156`** (`-0.0184` to `-0.0126`), **`p = 7.72e-26`** |

**Key Findings:**
1. **Symmetric Extreme Overconfidence on BOTH FP and FN Errors (Once the Raw-Probability Tautology is Fixed):** Evaluated properly on the identical `[0.5, 1.0]` predicted-class error confidence scale (`P(fg)` on FP vs `1 - P(fg)` on FN), **both** error types exhibit extreme peak overconfidence near `1.0` (`median = 1.0000` vs `0.9998` in `dice`, `0.9971` vs `0.9993` in `dice_bce`). The large `+0.43` gap observed prior to Patch 1 was purely an artifact of thresholding; on the non-tautological scale, peak FP–FN asymmetry is tiny in Pure Dice (`+0.0189`, `p = 0.0311`) and absent in Dice+BCE (`+0.0078`, `p = 0.7644`), while **component-mean error confidence is actually higher on FN than FP** in both arms (`-0.0237`, `p = 2.03e-4` in `dice`; `-0.0201`, `p = 8.08e-4` in `dice_bce`).
2. **Pure Dice Significantly Sharpens Boundary Probabilities Relative to Dice+BCE:** Pure Dice collapses `±2 mm` boundary-shell entropy relative to Dice+BCE (`0.1496` vs `0.1645` nats, paired diff `-0.0156`, `95% CI -0.0184 to -0.0126`, **`p = 7.72e-26`**) and pushes both `fp_pred_conf_peak` (`p = 5.57e-5`) and `fn_pred_conf_peak` (`p = 5.90e-4`) closer to `1.0`.
3. **Massive Boundary Calibration Collapse Masked by Far-Background Voxels:** Global ECE appears negligible (`0.00286` / `0.00300`) solely because far-background voxels (`>5 mm`, ECE `0.00018` / `0.00024`) dominate the 3D crop. Restricting to a `5 mm` physical ROI increases ECE **13.1× (`dice`) / 12.9× (`dice_bce`)** (`p = 3.83e-49`), and within **`0–1 mm`** of the true physical nodule surface calibration collapses to **ECE `0.2120` (`dice`) / `0.2104` (`dice_bce`)** (**>70× global**, **`p = 3.83e-49`** vs `5 mm` FG and `>5 mm`), reaching pooled `0–1 mm` ECE **`0.233`** (`dice`) and **`0.220`** (`dice_bce`) on `>10mm` nodules (Figure 3).

---

## 4. Finding 3 — Bridge: Strictly Per-Arm Failure Detection AUROC & AUPRC
*Source: `results/stats_failure_detection.csv`, `results/figure4_roc_source.csv`, `figures/fig4_failure_detector_roc.png`. Zero cross-arm pooling; all 95% CIs are patient-cluster bootstrapped (`146` patient clusters).*

### A. Pure Dice Arm (`dice`, `n = 289` OOF Test)
*Strict `Dice >= 0.90` had `0 / 12` >15% silent failures (`na_reason = single_class_in_subset`).*

| Predictor | `Dice >= 0.85` (`n = 77, pos = 27`) AUROC (95% CI) / AUPRC | All OOF Test (`n = 289, pos = 205`) AUROC (95% CI) / AUPRC |
|---|---:|---:|
| **Native FG Confidence (`1 - conf`, baseline)** | `0.3874` (`0.2467–0.5439`) / `0.2979` | `0.5592` (`0.4850–0.6377`) / `0.7434` |
| **GT Boundary-Shell Entropy (`±2 mm`)** | **`0.6422`** (`0.4817–0.7991`) / **`0.5607`** | `0.5333` (`0.4621–0.6026`) / `0.7801` |
| **Pred Boundary-Shell Entropy (`±2 mm`, GT-free)** | **`0.6267`** (`0.4629–0.7816`) / **`0.5336`** | `0.5692` (`0.4986–0.6449`) / `0.7816` |
| **MC-Dropout Volume Rel. Var (`Var / Mean²`)** | **`0.6185`** (`0.4774–0.7470`) / `0.4262` | **`0.6256`** (`0.5592–0.6918`) / **`0.8007`** |
| **TTA Volume Rel. Var (`Var / Mean²`)** | `0.4200` (`0.2815–0.5714`) / `0.3220` | `0.6111` (`0.5412–0.6809`) / `0.7861` |
| **`\|Signed Boundary-Shell Prob Asymmetry\|`** | `0.4156` (`0.2735–0.5774`) / `0.3088` | `0.5366` (`0.4657–0.6105`) / `0.7315` |
| **Surface-to-Volume Ratio (`mm⁻¹`, pred)** | `0.3785` (`0.2314–0.5313`) / `0.2851` | `0.5192` (`0.4379–0.6036`) / `0.7315` |

### B. Dice + BCE Arm (`dice_bce`, `n = 289` OOF Test)

| Predictor | Strict `Dice >= 0.90` (`n = 18, pos = 2`) AUROC (95% CI) / AUPRC | `Dice >= 0.85` (`n = 66, pos = 18`) AUROC (95% CI) / AUPRC | All OOF Test (`n = 288–289, pos = 195–196`) AUROC (95% CI) / AUPRC |
|---|---:|---:|---:|
| **Native FG Confidence (`1 - conf`, baseline)** | `0.4062` (`0.0000–0.9412`) / `0.1806` | `0.5648` (`0.4286–0.7037`) / `0.3200` | **`0.6697`** (`0.6032–0.7336`) / `0.7881` |
| **TTA Volume Rel. Var (`Var / Mean²`)** | **`0.7188`** (`0.2500–1.0000`) / **`0.5909`** | **`0.6678`** (`0.5238–0.8043`) / **`0.4050`** | `0.5868` (`0.5192–0.6579`) / `0.7378` |
| **Pred Boundary-Shell Entropy (`±2 mm`, GT-free)** | `0.4375` (`0.0000–0.9390`) / `0.1838` | **`0.6146`** (`0.4600–0.7561`) / `0.3942` | `0.5552` (`0.4828–0.6274`) / `0.7427` |
| **GT Boundary-Shell Entropy (`±2 mm`)** | `0.3750` (`0.0000–0.8235`) / `0.1422` | `0.6123` (`0.4565–0.7473`) / `0.3742` | `0.5200` (`0.4469–0.5913`) / `0.7047` |
| **MC-Dropout Volume Rel. Var (`Var / Mean²`)** | **`0.6250`** (`0.1765–1.0000`) / `0.3269` | `0.5602` (`0.3989–0.7048`) / `0.3848` | `0.6396` (`0.5801–0.6963`) / **`0.7899`** |
| **`\|Signed Boundary-Shell Prob Asymmetry\|`** | `0.5000` (`0.0000–1.0000`) / `0.5556` | `0.4954` (`0.3504–0.6404`) / `0.2914` | `0.6174` (`0.5501–0.6845`) / `0.7606` |
| **Surface-to-Volume Ratio (`mm⁻¹`, pred)** | `0.4688` (`0.0000–1.0000`) / `0.3056` | `0.4722` (`0.3246–0.6386`) / `0.2917` | `0.5958` (`0.5225–0.6694`) / `0.7624` |

**Bridge Takeaway:**
- Among **high-Dice segmentations** (where silent volumetry failures occur), native mean foreground confidence fails systematically (`AUROC = 0.3874` in Pure Dice `Dice >= 0.85`; `0.4062` in Dice+BCE `Dice >= 0.90`; `0.5648` in Dice+BCE `Dice >= 0.85`).
- Lightweight **GT-free** boundary-aware and perturbation-variance predictors consistently outperform native confidence in the high-Dice regime:
  - Under Pure Dice (`Dice >= 0.85`, `n = 77`), **GT-free predicted boundary-shell entropy** (`AUROC = 0.6267`, `AUPRC = 0.5336` vs baseline `0.3874` / `0.2979`) and **MC-Dropout volume relative variance** (`AUROC = 0.6185`, `AUPRC = 0.4262`) lead.
  - Under Dice+BCE, **TTA volume relative variance** leads on both strict `Dice >= 0.90` (`AUROC = 0.7188`, `AUPRC = 0.5909`) and `Dice >= 0.85` (`AUROC = 0.6678`, `AUPRC = 0.4050`), followed by **GT-free predicted boundary-shell entropy** (`AUROC = 0.6146` on `Dice >= 0.85`).

---

## 5. Reproducibility & Verification Status
- **End-to-End Automated Audit (`src.eval.verify_reproducibility`):** **5/5 checks `PASS`** (`zero_fold_patient_leakage`, `master_audit_dice_integrity`, `master_audit_dice_bce_integrity`, `figure_source_and_stats_exact_match`, `four_figures_300dpi`), with SHA-256 hashes of all configs, CSVs, and 300-DPI figures logged in `results/manifest.json`.
- **Unit Test Suite (`pytest -v tests/`):** **`25 / 25` passing** (geometry, 5-fold zero-leakage, polygon radius consistency, unified `(48, 64, 64)` @ `0.75 mm` resampling/augmentation, non-tautological FP/FN error confidence, missed-lesion metric, hardware provenance logging, and unpooled per-arm statistics).
- **Documented NA Entries:** Every `NaN` in `master_audit_*.csv` carries an explicit `na_reason` (`0` undocumented NaNs): `289/289` rows in `dice` and `288/289` rows in `dice_bce` carry expected conditional `na_reason` tags (primarily `missed_lesion_peak_fg_prob:dice_ge_0.10` for detected nodules, plus `no_fp_voxels` / `no_fn_voxels` / `empty_pred_mask` where applicable).
