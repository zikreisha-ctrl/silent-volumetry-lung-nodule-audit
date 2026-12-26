# Silent Volumetry Failure and Asymmetric Confidence Inversion in High-Dice Lung Nodule Segmentation

**Preprint:** [Read the full manuscript (PDF)](paper/manuscript.pdf) | [LaTeX source](paper/manuscript.tex)

A complete, reproducible, solo medical-imaging ML research benchmark built on public LIDC-IDRI 3D lung nodule CT scans with multi-radiologist 50% consensus masks, real native DICOM physical voxel spacing, and strictly out-of-fold **5-fold patient-level cross-validation**.

## Scientific Questions
1. **High-Dice Silent Volumetry Failure:** Among 3D lung nodule segmentations achieving Dice `>= 0.90`, what fraction still exceed clinical volumetry repeatability benchmarks (`±15%` and `±25%` physical volume error) due to same-sign systematic boundary bias?
2. **Asymmetric Predicted-Class Error Confidence & Boundary Calibration Collapse:** Under pure Dice training vs. Dice+BCE calibration control, how does **predicted-class error confidence** compare on the exact same `[0.5, 1.0]` scale between false-positive regions (`fp_pred_conf_peak` / `fp_pred_conf_mean`, computed on `P(fg)` inside `pred & ~gt`) and false-negative regions (`fn_pred_conf_peak` / `fn_pred_conf_mean`, computed on `1 - P(fg)` inside `gt & ~pred`)? For whole-lesion misses (`dice < 0.10`), what is the untruncated peak foreground probability (`missed_lesion_peak_fg_prob = max(prob[gt])`)? And how severely does background-voxel dominance mask calibration collapse behind low global ECE while 5 mm foreground-ROI and `0–1 mm` boundary ECE degrade?
3. **Bridge — Failure Detection:** Evaluated strictly per loss arm on out-of-fold `test` predictions (`n = 289` nodules across `146` patients, zero cross-arm pooling), does native mean foreground confidence fail to detect high-Dice silent volumetry errors, and can lightweight boundary-aware or variance predictors (boundary-shell entropy, surface-to-volume ratio, signed boundary-shell probability asymmetry, `tta_volume_rel_var`, and `mc_dropout_volume_rel_var` — scale-normalized squared CV `Var / Mean²`) flag them reliably?

---

## Repository Structure
```text
configs/
  cohort_config.yaml         # Dataset source, hard caps, consensus rules, 5-fold patient-level CV
  train_config.yaml          # 3D U-Net / 2.5D fallback, unified (48,64,64) @ 0.75 mm grid, Dice vs Dice+BCE
  eval_config.yaml           # Audit thresholds, 5mm FG ROI, boundary shells, strict OOF test & bootstrap config
  figure_config.yaml         # 300-DPI publication figure styles and filenames
src/
  data/
    lidc_acquire.py          # Lightweight HF Parquet downloader, DICOM HU/spacing decoder, LIDC XML consensus
    splits.py                # 5-fold rotating (3 train / 1 val / 1 test) patient-level CV & verify_zero_fold_leakage
    dataset.py               # Exact physical-space resampling (48,64,64 @ 0.75 mm) + train-only 3D aug + CoordConv
  models/
    unet3d.py                # Primary Lightweight 3D U-Net with InstanceNorm3d + Dropout3d
    unet25d.py               # Documented 2.5D U-Net fallback for constrained VRAM
    losses.py                # Controlled SoftDiceLoss vs DiceBCELoss
    train.py                 # Resumable 5-fold CV CLI (--fold, --smoke-test, --arm, --arch, --resume) + TTA/MC-Dropout
  metrics/
    geometry.py              # Physical volume (mm^3), equiv. diameter (mm), anisotropic 3D signed EDT, SVR
    audit_metrics.py         # Volumetry, global/FG/boundary ECE, non-tautological FP/FN error confidence, rel-var predictors
  eval/
    audit_engine.py          # Out-of-fold master audit exporter (master_audit_dice.csv, master_audit_dice_bce.csv)
    stats_and_figures.py     # Per-arm patient-cluster bootstrap, paired Wilcoxon/bootstrap cross-arm tests, 4x 300-DPI figs
    verify_reproducibility.py# End-to-end integrity assertions & SHA-256 results/manifest.json builder
  utils/
    seeding.py               # Deterministic Python/NumPy/PyTorch/CUDA seeding & environment logging
notebooks/
  colab_t4_runner.ipynb      # Resumable 5-fold x 2-arm Google Colab T4 notebook with Google Drive persistence
paper/
  manuscript.pdf             # Compiled preprint manuscript PDF
  manuscript.tex             # LaTeX manuscript source (references figures/ via \graphicspath)
results/                     # Cohort manifest, 5-fold CV splits, and verified 5-fold OOF audit CSVs & manifest.json (trained on Google Colab NVIDIA L4 GPU)
figures/                     # Four 300-DPI publication-grade PNG figures generated strictly from OOF results CSVs
tests/                       # Geometry, zero-fold-leakage, resampling, non-tautological audit metrics, and stats pytest suite
RESULTS_SUMMARY.md           # Empirical cohort & patched OOF results summary (traced exclusively to results/*.csv)
```

---

## Quick Start (Local CPU Verification)

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
*(On CPU-only machines, install PyTorch CPU wheels via `pip install torch --index-url https://download.pytorch.org/whl/cpu`.)*

### 2. Phase 1 — Acquire Lightweight LIDC-IDRI Cohort & Generate 5-Fold Patient-Level CV Splits
Obeys strict hard download caps (`1.04 GiB` compressed `<= 15 GB`; `1.07 GiB` on-disk footprint `<= 40 GB`; never downloads the full ~125 GB LIDC-IDRI archive).
```bash
PYTHONPATH=. python3 -m src.data.lidc_acquire --config configs/cohort_config.yaml
PYTHONPATH=. python3 -m src.data.splits --config configs/cohort_config.yaml
PYTHONPATH=. pytest -v tests/test_phase1_geometry_and_splits.py
```

### 3. Fast 1-Fold End-to-End Smoke Test (16 Nodules, 2 Epochs)
```bash
PYTHONPATH=. python3 -m src.models.train \
  --arm dice --smoke-test --fold 0 \
  --cohort-csv results/cohort_manifest.csv \
  --folds-csv results/cv_folds.csv \
  --output-dir checkpoints

PYTHONPATH=. python3 -m src.models.train \
  --arm dice_bce --smoke-test --fold 0 \
  --cohort-csv results/cohort_manifest.csv \
  --folds-csv results/cv_folds.csv \
  --output-dir checkpoints
```

### 4. Full 5-Fold Patient-Level CV (Recommended on Free Google Colab T4)
```bash
for fold in 0 1 2 3 4; do
  for arm in dice dice_bce; do
    PYTHONPATH=. python3 -m src.models.train \
      --arm "$arm" --arch unet3d --fold "$fold" --resume \
      --cohort-csv results/cohort_manifest.csv \
      --folds-csv results/cv_folds.csv \
      --output-dir checkpoints
  done
done
```
*Completed folds are automatically skipped on restart, and interrupted folds resume from `checkpoints/<arm>_<arch>/fold_<k>/last_checkpoint.pt`. Switch `--arch unet25d` if GPU VRAM is tight.*

### 5. Phases 3–5 — Out-of-Fold Audit (`n = 289`), Per-Arm Statistics, 300-DPI Figures & Verification
```bash
PYTHONPATH=. python3 -m src.eval.audit_engine \
  --cohort-csv results/cohort_manifest.csv \
  --folds-csv results/cv_folds.csv \
  --pred-root checkpoints \
  --arch unet3d \
  --output-dir results

PYTHONPATH=. python3 -m src.eval.stats_and_figures \
  --results-dir results \
  --figures-dir figures

PYTHONPATH=. python3 -m src.eval.verify_reproducibility --repo-root .
PYTHONPATH=. pytest -v tests/
```

---

## Free Google Colab T4 Workflow
1. Open [notebooks/colab_t4_runner.ipynb](notebooks/colab_t4_runner.ipynb) in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Run Cell 1 to verify T4 VRAM (`15 GB`) and mount Google Drive (`/content/drive/MyDrive/silent_volumetry_audit_5fold`).
3. Run Cells 2–4 to clone/pull the repo, acquire the lightweight LIDC-IDRI consensus cohort (`289` nodules, `146` patients), generate `results/cv_folds.csv`, and pass the 1-fold 16-nodule smoke test.
4. Run Cell 5 to train all 5 folds × 2 loss arms (`dice`, `dice_bce`) at `(48, 64, 64)` @ `0.75 mm` with automatic per-fold Google Drive checkpointing; if a Colab session disconnects, simply re-run Cell 5 (`--resume` skips completed folds and resumes the active fold).
5. Run Cell 6 to generate all strictly out-of-fold `n = 289` audit CSVs, per-arm statistical tables, 300-DPI figures, `results/manifest.json`, and sync outputs to Google Drive.

*Hardware provenance:* The verified 5-fold out-of-fold results committed in `results/` and `figures/` were trained on a **Google Colab `NVIDIA L4` GPU** (`22.0 GB` VRAM, CUDA `13.0`; peak allocated VRAM `1.33 GB`, ~`5.2 min`/fold), well within free Colab `T4` (`15 GB` VRAM) limits.

---

## Key Metric Definitions
- **`fp_pred_conf_peak` / `fp_pred_conf_mean`:** Connected-component peak / mean predicted-class confidence `P(fg)` inside `fp_mask = (prob >= 0.5) & (~gt)` (scale `[0.5, 1.0]`).
- **`fn_pred_conf_peak` / `fn_pred_conf_mean`:** Connected-component peak / mean predicted-class confidence `1 - P(fg)` inside `fn_mask = gt & (prob < 0.5)` (scale `[0.5, 1.0]`).
- **`missed_lesion_peak_fg_prob`:** Untruncated `max(prob[gt])` computed strictly for whole-lesion misses (`dice < 0.10`); `NaN` with explicit `na_reason` otherwise.
- **`tta_volume_rel_var` / `mc_dropout_volume_rel_var`:** Scale-normalized squared coefficient of variation (`Var / Mean²`, `ddof=1`) of physical volume predictions (`mm³`) across TTA flip views or MC-Dropout passes.
