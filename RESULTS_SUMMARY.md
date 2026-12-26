# Empirical Results Summary

**Project:** Silent Volumetry Failure and Asymmetric Confidence Inversion in High-Dice Lung Nodule Segmentation  
**Status:** **Patched Pipeline Ready — Pending 5-Fold Colab T4 Run.**  
All stale single-split CPU (`val + test`, `n = 95`) audit CSVs, statistical tables, and PNG figures from commit `c04d014` have been intentionally cleared so stale pre-patch metrics are never mixed with the patched codebase. Zero synthetic or fabricated numbers are reported below.

---

## 1. Preserved Real LIDC-IDRI Cohort & 5-Fold Patient-Level CV (`results/cohort_manifest.csv`, `results/cv_folds.csv`)
- **Source:** Curated public LIDC-IDRI nodule-slab release (`tirandazdylan/lidc-nodule-slabs`, CC BY 3.0; verbatim IDC v24 DICOM slices + TCIA `LIDC-XML-only.zip` radiologist contours).
- **Footprint:** `1.0397 GiB` (`1,116,404,883` B) compressed download (`<= 15 GB` cap); `1.0699 GiB` total on-disk footprint (`<= 40 GB` cap).
- **Consensus Rule:** Multi-radiologist 50% voxel consensus (`votes >= ceil(0.5 * K)`) strictly across nodule groups annotated by `K >= 3` distinct LIDC radiologists (`K=3`: `100`, `K=4`: `189`; single-reader `K=1` [`45`] and `K=2` [`28`] groups excluded).
- **Final Cohort:** **`n = 289` consensus nodules** across **`146` unique patients** and 4 CT vendors (GE `91`, Philips `74`, Toshiba `64`, Siemens `60`):
  - Size bins (real physical equivalent spherical diameter): `<6mm`: `93`, `6-10mm`: `115`, `>10mm`: `81`.
  - Real DICOM voxel spacing ranges: in-plane `0.496–0.898 mm` (median `0.672 mm`), through-plane `0.450–3.000 mm` (median `1.250 mm`).
- **5-Fold Patient-Level Stratified CV (`results/cv_folds.csv`, `seed = 42`, `verify_zero_fold_leakage` verified):**
  - Rotating `3 train / 1 val / 1 test` design: checkpoint selection uses strictly inner `val`, and every one of the `289` nodules (`146` patients) receives a strictly **out-of-fold** `test` prediction in exactly 1 fold (eliminating `val + test` mixing):
    - Fold `0` OOF `test`: `60` nodules (`30` patients: `19 <6mm`, `25 6-10mm`, `16 >10mm`)
    - Fold `1` OOF `test`: `58` nodules (`29` patients: `13 <6mm`, `25 6-10mm`, `20 >10mm`)
    - Fold `2` OOF `test`: `54` nodules (`29` patients: `16 <6mm`, `24 6-10mm`, `14 >10mm`)
    - Fold `3` OOF `test`: `71` nodules (`29` patients: `32 <6mm`, `23 6-10mm`, `16 >10mm`)
    - Fold `4` OOF `test`: `46` nodules (`29` patients: `13 <6mm`, `18 6-10mm`, `15 >10mm`)
- **Unified Working Grid & Controlled Arms (`configs/train_config.yaml`):**
  - Unified `(48, 64, 64)` working grid at `0.75 mm` isotropic spacing (`36.0 × 48.0 × 48.0 mm` physical FOV covering `100%` of cohort GT extents) with training-only 3D random axis-flip, 90-degree axial rotation, and shift/HU jitter augmentation.
  - Identical `LightweightUNet3D` architecture (`Dropout3d p=0.15`, 4-channel CoordConv `[HU, z, y, x]`, `40` epochs/fold, `AdamW`, cosine schedule) across Pure Soft Dice (`dice`) vs. `0.5*Dice + 0.5*BCE` (`dice_bce`).

---

## 2. Methodological Fixes Applied Before Colab T4 5-Fold Execution
1. **Fixed Tautological FP vs. FN Confidence Metric (`src/metrics/audit_metrics.py`):**
   - Replaced raw-probability comparison inside threshold-partitioned masks with **predicted-class error confidence** on the identical `[0.5, 1.0]` scale: `fp_pred_conf_peak`/`fp_pred_conf_mean` on `prob` inside `fp_mask`, and `fn_pred_conf_peak`/`fn_pred_conf_mean` on `1.0 - prob` inside `fn_mask`.
   - Added `missed_lesion_peak_fg_prob` computed strictly for whole-lesion misses (`dice < 0.10`, taking untruncated `max(prob[gt])`; `NaN` with explicit `na_reason` otherwise).
2. **Removed Non-Independent Cross-Arm Pooling (`src/eval/stats_and_figures.py`):**
   - Removed all `pooled_both_arms` rows that stacked identical nodules across `dice` and `dice_bce`.
   - All summary estimates, patient-cluster bootstrap 95% CIs, and failure-detection AUROC/AUPRC tables are computed strictly per arm on `n = 289` out-of-fold `test` predictions, with paired Wilcoxon signed-rank tests and paired patient-cluster bootstrap 95% CIs for cross-arm comparisons.
   - Updated Figure 2 (`fig2_fp_fn_confidence_and_ece_gap.png`) to plot `fp_pred_conf_peak` vs. `fn_pred_conf_peak` (`[0.5, 1.0]`) alongside Global vs. 5 mm Foreground vs. `0–1 mm` Boundary ECE.
3. **Metric Naming & Polygon Hygiene (`src/metrics/audit_metrics.py`, `src/data/lidc_acquire.py`):**
   - Renamed `tta_volume_variance` / `mc_dropout_volume_variance` to `tta_volume_rel_var` / `mc_dropout_volume_rel_var` (scale-normalized squared CV = `Var / Mean²`).
   - Unified inclusion and exclusion polygon boundary-point radius handling (`LIDC_POLYGON_CONTAINS_RADIUS = 0.0`) in `parse_series_reader_annotations`.

---

## 3. Generating the Full 5-Fold Out-of-Fold Empirical Tables & Figures
Run [`notebooks/colab_t4_runner.ipynb`](notebooks/colab_t4_runner.ipynb) on a free Google Colab T4 GPU (per-fold Drive checkpointing enabled) to generate:
- `results/master_audit_dice.csv` & `results/master_audit_dice_bce.csv` (`n = 289` out-of-fold test nodules each)
- `results/stats_cluster_bootstrap.csv`, `results/stats_hypothesis_tests.csv`, `results/stats_failure_detection.csv`, `results/figure4_roc_source.csv`, `results/calibration_curves_source.csv`
- `figures/fig1_dice_vs_signed_volume_error.png`, `figures/fig2_fp_fn_confidence_and_ece_gap.png`, `figures/fig3_boundary_stratified_calibration.png`, `figures/fig4_failure_detector_roc.png` (all 300 DPI)
- `results/manifest.json` (verified end-to-end by `src.eval.verify_reproducibility`)
