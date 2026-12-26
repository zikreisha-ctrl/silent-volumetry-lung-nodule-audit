# Empirical Results Summary

**Project:** Silent Volumetry Failure and Asymmetric Confidence Inversion in High-Dice Lung Nodule Segmentation  
**Data & Provenance:** Every number below is traced directly to real experiment CSVs generated from public LIDC-IDRI 3D CT data (`results/cohort_manifest.csv`, `results/splits.csv`, `results/master_audit_dice.csv`, `results/master_audit_dice_bce.csv`, `results/calibration_curves_source.csv`, `results/stats_cluster_bootstrap.csv`, `results/stats_hypothesis_tests.csv`, and `results/stats_failure_detection.csv`). Zero synthetic or placeholder values are used.

---

## 1. Cohort & Experimental Setup
- **Source:** Curated public LIDC-IDRI nodule-slab release (`tirandazdylan/lidc-nodule-slabs`, CC BY 3.0; verbatim IDC v24 DICOM slices + TCIA `LIDC-XML-only.zip` radiologist contours).
- **Footprint:** `1.0397 GiB` (`1,116,404,883` B) compressed download (`<= 15 GB` cap); `1.0699 GiB` total on-disk footprint (`<= 40 GB` cap).
- **Consensus Rule:** Multi-radiologist 50% voxel consensus (`votes >= ceil(0.5 * K)`) strictly across nodule groups annotated by `K >= 3` distinct LIDC radiologists (`K=3`: `100`, `K=4`: `189`; single-reader `K=1` [`45`] and `K=2` [`28`] groups excluded).
- **Final Cohort:** **`n = 289` consensus nodules** across **`146` unique patients** and 4 CT vendors (GE `91`, Philips `74`, Toshiba `64`, Siemens `60`):
  - Size bins (real physical equivalent spherical diameter): `<6mm`: `93`, `6-10mm`: `115`, `>10mm`: `81`.
  - Real DICOM voxel spacing ranges: in-plane `0.496–0.898 mm` (median `0.672 mm`), through-plane `0.450–3.000 mm` (median `1.250 mm`).
- **Patient-Level Splits (zero patient overlap verified):**
  - `train`: `194` nodules (`95` patients: `64 <6mm`, `78 6-10mm`, `52 >10mm`)
  - `val`: `44` nodules (`22` patients: `12 <6mm`, `19 6-10mm`, `13 >10mm`)
  - `test`: `51` nodules (`29` patients: `17 <6mm`, `18 6-10mm`, `16 >10mm`)
- **Controlled Two-Arm Training:** Identical `LightweightUNet3D` (`789,553` parameters, `Dropout3d p=0.15`, `32×48×48` working grid at `1.0 mm` isotropic covering `100%` of cohort physical extents, 4-channel CoordConv `[HU, z, y, x]`, `35` epochs, `AdamW`, cosine schedule, `seed = 42`), differing strictly in loss function: Pure Soft Dice (`dice`) vs. `0.5*Dice + 0.5*BCE` (`dice_bce`). All predictions were resampled back to each nodule's exact native DICOM grid prior to audit.
- **Evaluated Held-Out Set:** `n = 95` out-of-sample nodules (`val + test`, `51` unseen patients; `<6mm`: `29`, `6-10mm`: `37`, `>10mm`: `29`). All 95% confidence intervals below use patient-level cluster bootstrap (`B = 2,000`, `seed = 42`).

---

## 2. Finding 1 — High-Dice Silent Volumetry Failure (#4)
*Source: `results/master_audit_dice.csv`, `results/master_audit_dice_bce.csv`, `results/stats_cluster_bootstrap.csv`, `figures/fig1_dice_vs_signed_volume_error.png`.*

| Metric (Held-Out `n = 95`, 51 Patients) | Pure Dice (`dice`) | Dice + BCE (`dice_bce`) | Paired Wilcoxon `p` |
|---|---:|---:|---:|
| Mean 3D Native Dice (95% CI) | `0.7497` (`0.7156–0.7812`) | `0.7562` (`0.7261–0.7842`) | `0.8528` |
| Median 3D Native Dice (95% CI) | `0.7911` (`0.7590–0.8108`) | `0.8000` (`0.7571–0.8194`) | `0.8528` |
| Mean Signed Volume Error % (95% CI) | `+12.60%` (`-2.60%` to `+30.66%`) | `+8.68%` (`-3.24%` to `+21.49%`) | **`0.0285`** |
| Mean Absolute Volume Error % (95% CI) | `42.99%` (`31.29%–56.26%`) | `37.37%` (`29.31%–45.63%`) | `0.9954` |
| Nodules Passing `Dice >= 0.90` | `4 / 95` (`4.2%`) | `5 / 95` (`5.3%`) | — |
| Silent Failure `>15%` among `Dice >= 0.90` | **`0 / 4` (`0.0%`)** | **`0 / 5` (`0.0%`)** | — |
| Silent Failure `>25%` among `Dice >= 0.90` | **`0 / 4` (`0.0%`)** | **`0 / 5` (`0.0%`)** | — |
| High-Dice Sensitivity Band `Dice >= 0.85` | `24 / 95` (`25.3%`) | `27 / 95` (`28.4%`) | — |
| Silent Failure `>15%` among `Dice >= 0.85` | **`4 / 24` (`16.7%`)** | **`14 / 27` (`51.9%`)** | — |
| All Held-Out Nodules Exceeding `±15%` / `±25%` | `65 / 95` (`68.4%`) / `50 / 95` (`52.6%`) | `69 / 95` (`72.6%`) / `50 / 95` (`52.6%`) | — |

**Key Geometric & Empirical Insight:**
1. **Exact Mathematical Bound on `±25%` at `Dice >= 0.90`:** For a binary segmentation with relative volume error $e = (V_{\text{pred}} - V_{\text{gt}}) / V_{\text{gt}}$, pure one-sided over-segmentation achieves $\text{Dice} = 2/(2+e)$ and pure under-segmentation achieves $\text{Dice} = 2(1+e)/(2+e)$. Consequently, $\text{Dice} \ge 0.90$ strictly bounds relative volume error to **$[-18.18\%, +22.22\%]$**: exceeding `±25%` at `Dice >= 0.90` is **mathematically impossible** (`±25%` requires $\text{Dice} \le 0.8889$), whereas exceeding `±15%` is possible only under strongly same-sign systematic bias.
2. **Real-World Silent Volumetry Failure Just Below `0.90`:** While only `4` (`dice`) and `5` (`dice_bce`) held-out nodules passed strict `Dice >= 0.90` under 35-epoch CPU-feasible training (with `0/4` and `0/5` exceeding `±15%`), in the **`Dice >= 0.85`** clinical high-overlap band **`16.7%` (`4/24`, Pure Dice)** and **`51.9%` (`14/27`, Dice+BCE)** still exceeded `±15%` physical volume error (e.g., `LIDC-IDRI-0892_S963106_N02` reached `Dice = 0.8893` while under-estimating tumor volume by `-19.31%`, missing `614.4 mm³`).
3. **Size-Stratified Vulnerability (Mann-Whitney U, `<6mm` vs `>10mm`, `n = 29` vs `29`):** Small `<6mm` nodules experienced nearly double the median absolute physical volume error of `>10mm` nodules (`44.19%` vs `23.72%`, `p = 0.0501` in `dice`; `44.24%` vs `24.89%`, `p = 0.0140` in `dice_bce`), accompanied by significantly lower Dice (`p = 4.95e-4` and `p = 3.48e-4`).

---

## 3. Finding 2 — Asymmetric Boundary Confidence Inversion & Calibration Collapse (#1)
*Source: `results/master_audit_dice.csv`, `results/master_audit_dice_bce.csv`, `results/stats_hypothesis_tests.csv`, `results/calibration_curves_source.csv`, `figures/fig2_fp_fn_confidence_and_ece_gap.png`, `figures/fig3_boundary_stratified_calibration.png`.*

| Metric (Held-Out `n = 95`) | Pure Dice (`dice`) | Dice + BCE (`dice_bce`) | Paired Wilcoxon (`dice` vs `dice_bce`) |
|---|---:|---:|---:|
| Global ECE — Mean (95% CI) | `0.00347` (`0.00267–0.00437`) | `0.00336` (`0.00254–0.00427`) | `p = 0.5476` |
| 5 mm Foreground-ROI ECE — Mean (95% CI) | **`0.04054`** (`0.03352–0.04776`) | **`0.03991`** (`0.03285–0.04765`) | `p = 0.4248` |
| Foreground vs Global ECE Inflation | **11.7×** (`p = 2.60e-17`) | **11.9×** (`p = 2.60e-17`) | — |
| `0–1 mm` Boundary ECE — Mean (95% CI) | **`0.20435`** (`0.18349–0.22387`) | **`0.20311`** (`0.18127–0.22478`) | `p = 0.9793` |
| `1–2 mm` Near-Boundary ECE — Mean | `0.07994` (`0.06595–0.09397`) | `0.08109` (`0.06649–0.09596`) | — |
| `2–5 mm` Perilesional ECE — Mean | `0.01349` (`0.00912–0.01814`) | `0.01249` (`0.00880–0.01646`) | — |
| `>5 mm` Far-Background ECE — Mean | `0.00019` (`0.00007–0.00034`) | `0.00011` (`0.00005–0.00020`) | — |
| FP Connected-Component Peak Prob — Mean (Median) | **`0.9226`** (`0.9966`) | **`0.9250`** (`0.9907`) | `p = 0.6655` |
| FN Missed-Region Peak Prob — Mean (Median) | `0.4893` (`0.4968`) | `0.4906` (`0.4959`) | `p = 0.5464` |
| Within-Nodule `FP Peak - FN Peak` Gap (Wilcoxon) | **`+0.4308`** (`n=87`, **`p = 5.46e-16`**) | **`+0.4333`** (`n=84`, **`p = 1.71e-15`**) | `p = 0.5432` |
| Within-Nodule `FP Mean - FN Mean` Gap (Wilcoxon) | **`+0.3565`** (`n=87`, **`p = 5.46e-16`**) | **`+0.3373`** (`n=84`, **`p = 1.71e-15`**) | **`p = 0.0091`** |
| `±2 mm` Boundary-Shell Entropy (Median, nats) | **`0.1754`** | `0.1962` | **`p = 1.80e-12`** |

**Key Findings:**
1. **Severe Asymmetric Confidence Inversion:** Across both arms, false-positive connected components exhibit median peak probabilities of **`0.997`** (`dice`) and **`0.991`** (`dice_bce`), compared to `< 0.50` inside missed true-lesion regions (`p = 5.46e-16` and `1.71e-15`). Pure Dice significantly collapses `±2 mm` boundary-shell entropy relative to Dice+BCE (`0.1754` vs `0.1962` nats, `p = 1.80e-12`) and significantly widens the mean FP-vs-FN confidence gap (`+0.3565` vs `+0.3373`, paired Wilcoxon `p = 0.0091`).
2. **Background Voxels Hide a >1,000× Boundary Calibration Collapse:** Global ECE appears deceptively near zero (`0.0035` / `0.0034`) solely because far-background voxels (`>5 mm` from the lesion, ECE `0.00019` / `0.00011`) dominate the 3D volume. Restricting to a `5 mm` physical ROI increases ECE **11.7×–11.9×** (`p = 2.60e-17`), and within `0–1 mm` of the physical nodule surface calibration collapses to **ECE `0.204` (`dice`) / `0.203` (`dice_bce`)** (`p = 2.60e-17` vs `>5 mm`), peaking at pooled `0–1 mm` ECE **`0.226`** (`dice`) and **`0.215`** (`dice_bce`) on `>10mm` nodules (Figure 3).

---

## 4. Finding 3 — Bridge: Failure Detection AUROC & AUPRC
*Source: `results/stats_failure_detection.csv`, `results/figure4_roc_source.csv`, `figures/fig4_failure_detector_roc.png`.*

- **Strict `Dice >= 0.90` Subset (`silent_fail_15` and `silent_fail_25`):** `0/4` positives (`dice`) and `0/5` positives (`dice_bce`) — AUROC/AUPRC recorded transparently as `NA` (`na_reason = single_class_in_subset`).
- **High-Dice Sensitivity Band (`Dice >= 0.85`, Target: `|vol_err| > 15%`) and Full Held-Out Cohort (`n = 95` per arm):**

| Predictor | Pooled `Dice >= 0.85` (`n=51, pos=18`) AUROC (95% CI) / AUPRC | Pure Dice `Dice >= 0.85` (`n=24, pos=4`) AUROC / AUPRC | Dice+BCE `Dice >= 0.85` (`n=27, pos=14`) AUROC / AUPRC | Pooled All Held-Out (`n=190, pos=134`) AUROC (95% CI) / AUPRC |
|---|---:|---:|---:|---:|
| **Native FG Confidence (`1 - conf`, baseline)** | `0.4394` (`0.2187–0.7378`) / `0.3806` | `0.1000` / `0.1164` | `0.5934` / `0.6312` | `0.5348` (`0.4049–0.6749`) / `0.7434` |
| **Pred Boundary-Shell Entropy (`±2mm`, GT-free)** | **`0.7256`** (`0.5427–0.8717`) / `0.5596` | **`0.7750`** / **`0.3513`** | **`0.6978`** / `0.7342` | `0.6071` (`0.5134–0.6946`) / `0.7879` |
| **MC-Dropout Volume Variance (`8` passes)** | **`0.7172`** (`0.5749–0.9189`) / **`0.6508`** | `0.3750` / `0.1600` | `0.6813` / **`0.7402`** | `0.6347` (`0.5660–0.7061`) / `0.8129` |
| **TTA Volume Variance (`4` flip views)** | `0.5370` (`0.3654–0.7718`) / `0.4208` | `0.3625` / `0.1649` | `0.5879` / `0.6103` | **`0.6728`** (`0.5675–0.7683`) / **`0.8378`** |
| **GT Boundary-Shell Entropy (`±2mm`)** | `0.5135` (`0.3378–0.7117`) / `0.3883` | `0.4375` / `0.1871` | `0.5055` / `0.5653` | `0.4015` (`0.3002–0.5047`) / `0.6860` |
| **`\|Signed Boundary-Shell Prob Asymmetry\|`** | `0.4192` (`0.2520–0.6453`) / `0.3306` | `0.0875` / `0.1152` | `0.5714` / `0.6085` | `0.5313` (`0.3947–0.6617`) / `0.7326` |
| **Surface-to-Volume Ratio (`mm^-1`, pred)** | `0.3316` (`0.1419–0.6031`) / `0.3021` | `0.1125` / `0.1171` | `0.4176` / `0.5369` | `0.4836` (`0.3593–0.6100`) / `0.7167` |

**Bridge Takeaway:** Native mean foreground confidence fails completely to detect high-Dice volumetry failures (AUROC `0.439` pooled on `Dice >= 0.85`, and `0.100` — actively inverted — under Pure Dice). By contrast, **GT-free predicted boundary-shell entropy (`±2 mm`)** achieves AUROC **`0.726`** pooled (`0.775` Pure Dice, `0.698` Dice+BCE) on `Dice >= 0.85` cases, while **MC-Dropout volume variance** achieves AUROC **`0.717`** (`AUPRC = 0.651`) on `Dice >= 0.85` and **TTA volume variance** leads across the full held-out cohort (`AUROC = 0.673` pooled, `0.694` Pure Dice, `AUPRC = 0.839`).

---

## 5. Limitations & Reproducibility Notes
1. **CPU Training Budget & Strict `Dice >= 0.90` Sample Size:** Training a lightweight `789K`-parameter 3D U-Net for 35 epochs on 194 training nodules yielded `median Dice = 0.791–0.800`, with only `4` (`dice`) and `5` (`dice_bce`) held-out nodules exceeding `0.90` (`0` silent failures at `>15%`). Running longer training or larger capacity on the provided free Colab T4 notebook (`notebooks/colab_t4_runner.ipynb`, e.g., `60–100` epochs or finer `0.75 mm` working grid) will populate the `Dice >= 0.90` bin more densely for higher-power evaluation of `15%–22.2%` silent failures.
2. **Evaluated Split Scope:** Primary audit tables report all `95` strictly out-of-sample nodules (`val` + `test`, `51` unseen patients, zero overlap with `train`); strict `test`-only (`n = 51`, `29` patients) bootstrap estimates are reported alongside in `results/stats_cluster_bootstrap.csv`.
3. **Documented NA Entries:** `8/95` rows (`dice`) and `11/95` rows (`dice_bce`) have documented `NA` entries strictly where a nodule had zero FP voxels or zero FN voxels (`na_reason` explicitly recorded; zero undocumented NaNs).
4. **Full Reproducibility Verification:** All `18/18` unit tests (`pytest -v tests/`) and all Phase 5 automated integrity checks (`python3 -m src.eval.verify_reproducibility --repo-root .`) pass, with SHA-256 hashes of every config, CSV, and 300-DPI figure logged in `results/manifest.json`.
