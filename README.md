# Silent Volumetry Failure and Asymmetric Confidence Inversion in High-Dice Lung Nodule Segmentation

A complete, reproducible, solo medical-imaging ML research benchmark built on public LIDC-IDRI 3D lung nodule CT scans with multi-radiologist 50% consensus masks and real native DICOM physical voxel spacing.

## Scientific Questions
1. **High-Dice Silent Volumetry Failure:** Among 3D lung nodule segmentations achieving Dice `>= 0.90`, what fraction still exceed clinical volumetry repeatability benchmarks (`±15%` and `±25%` physical volume error) due to same-sign systematic boundary bias?
2. **Asymmetric Boundary Confidence Inversion:** Under pure Dice training vs. Dice+BCE calibration control, is connected-component peak predicted probability inside false-positive (FP) blobs systematically higher than inside missed true-lesion false-negative (FN) regions, and does background-voxel dominance mask this behind low global ECE while 5 mm foreground-ROI and boundary-distance-stratified calibration collapse?
3. **Bridge — Failure Detection:** Does native mean foreground confidence fail to detect `Dice >= 0.90` silent volumetry errors, and can lightweight boundary-aware or variance predictors (boundary-shell entropy, surface-to-volume ratio, signed boundary-shell probability asymmetry, TTA volume variance, and MC-Dropout volume variance) flag them reliably?

---

## Repository Structure
```text
configs/
  cohort_config.yaml         # Dataset source, hard caps, consensus rules, patient-level splits
  train_config.yaml          # 3D U-Net / 2.5D fallback, patch FOV, augmentations, Dice vs Dice+BCE
  eval_config.yaml           # Audit thresholds, 5mm FG ROI, boundary shells, bootstrap config
  figure_config.yaml         # 300-DPI publication figure styles and filenames
src/
  data/
    lidc_acquire.py          # Lightweight HF Parquet downloader, DICOM HU/spacing decoder, LIDC XML consensus
    splits.py                # Patient-level stratified train/val/test split generator & anti-leakage guard
    dataset.py               # Exact physical-space resampling + CoordConv NodulePatchDataset
  models/
    unet3d.py                # Primary Lightweight 3D U-Net with InstanceNorm3d + Dropout3d
    unet25d.py               # Documented 2.5D U-Net fallback for constrained VRAM
    losses.py                # Controlled SoftDiceLoss vs DiceBCELoss
    train.py                 # Reproducible CLI (--smoke-test, --arm, --arch, --resume) + TTA/MC-Dropout
  metrics/
    geometry.py              # Physical volume (mm^3), equiv. diameter (mm), anisotropic 3D signed EDT, SVR
    audit_metrics.py         # Volumetry, global/FG/boundary ECE, FP/FN connected-component stats, predictors
  eval/
    audit_engine.py          # Master audit CSV exporter (master_audit_dice.csv, master_audit_dice_bce.csv)
    stats_and_figures.py     # Patient-cluster bootstrap, Wilcoxon/Mann-Whitney, AUROC/AUPRC, 4x 300-DPI figs
    verify_reproducibility.py# End-to-end integrity assertions & SHA-256 results/manifest.json builder
  utils/
    seeding.py               # Deterministic Python/NumPy/PyTorch/CUDA seeding & environment logging
notebooks/
  colab_t4_runner.ipynb      # Resumable Google Colab T4 notebook with Google Drive checkpoint persistence
results/                     # Master audit CSVs, statistical tables, acquisition plan, manifest.json
figures/                     # Four 300-DPI publication-grade PNG figures generated strictly from results CSVs
tests/                       # Geometry, zero-leakage, resampling, audit metrics, and statistical pytest suite
RESULTS_SUMMARY.md           # Empirical findings traced directly to results/*.csv
```

---

## Quick Start (Local CPU)

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
*(On CPU-only laptops, install PyTorch CPU wheels via `pip install torch --index-url https://download.pytorch.org/whl/cpu`.)*

### 2. Phase 1 — Acquire Lightweight LIDC-IDRI Cohort & Generate Patient-Level Splits
Obeys strict hard download caps (`1.04 GiB` compressed `<= 15 GB`; `1.07 GiB` on-disk footprint `<= 40 GB`; never downloads the full ~125 GB LIDC-IDRI archive).
```bash
PYTHONPATH=. python3 -m src.data.lidc_acquire --config configs/cohort_config.yaml
PYTHONPATH=. python3 -m src.data.splits --config configs/cohort_config.yaml
PYTHONPATH=. pytest -v tests/test_phase1_geometry_and_splits.py
```

### 3. Phase 2 — Controlled Segmentation Training (`dice` vs `dice_bce`)
#### Smoke Test (16 nodules, 2 epochs, zero patient leakage)
```bash
PYTHONPATH=. python3 -m src.models.train \
  --arm dice --smoke-test \
  --cohort-csv results/cohort_manifest.csv \
  --split-csv results/splits.csv \
  --output-dir checkpoints

PYTHONPATH=. python3 -m src.models.train \
  --arm dice_bce --smoke-test \
  --cohort-csv results/cohort_manifest.csv \
  --split-csv results/splits.csv \
  --output-dir checkpoints
```

#### Full Controlled Run (Resumable Across Interruptions)
```bash
PYTHONPATH=. python3 -m src.models.train \
  --arm dice --arch unet3d --resume \
  --cohort-csv results/cohort_manifest.csv \
  --split-csv results/splits.csv \
  --output-dir checkpoints

PYTHONPATH=. python3 -m src.models.train \
  --arm dice_bce --arch unet3d --resume \
  --cohort-csv results/cohort_manifest.csv \
  --split-csv results/splits.csv \
  --output-dir checkpoints
```
*If GPU VRAM is tight, switch `--arch unet25d` to invoke the documented 2.5D multi-slice U-Net fallback while preserving both loss arms and all audit metrics.*

#### Resume After Session Timeout
Re-run the exact full command above with `--resume`; training automatically reloads `checkpoints/<arm>_<arch>/last_checkpoint.pt` (model weights, optimizer state, LR scheduler state, epoch counter, and history).

### 4. Phase 3 — Unified Audit Engine
```bash
PYTHONPATH=. python3 -m src.eval.audit_engine \
  --cohort-csv results/cohort_manifest.csv \
  --split-csv results/splits.csv \
  --pred-root checkpoints \
  --arch unet3d \
  --output-dir results
```

### 5. Phase 4 — Statistical Audit & 300-DPI Publication Figures
```bash
PYTHONPATH=. python3 -m src.eval.stats_and_figures \
  --results-dir results \
  --figures-dir figures
```

### 6. Phase 5 — Reproducibility Verification & Test Suite
```bash
PYTHONPATH=. pytest -v tests/
PYTHONPATH=. python3 -m src.eval.verify_reproducibility --repo-root .
```

---

## Free Google Colab T4 Workflow
1. Open [notebooks/colab_t4_runner.ipynb](notebooks/colab_t4_runner.ipynb) in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Run Cell 1 to verify T4 VRAM (`15 GB`) and mount Google Drive (`/content/drive/MyDrive/silent_volumetry_audit/checkpoints`).
3. Run Cells 2–4 to clone the repo, build the lightweight LIDC-IDRI consensus cohort, and pass the 16-nodule smoke test.
4. Run Cell 5 to train both `dice` and `dice_bce` arms with automatic per-epoch Drive checkpointing; if a 2–4 hr Colab session disconnects, simply re-run Cell 5 (`--resume` continues from the last saved epoch).
5. Run Cell 6 to generate all master audit CSVs, statistical tables, 300-DPI figures, and `results/manifest.json`.

---

## Expected Outputs
- `results/PHASE1_ACQUISITION_PLAN.md`, `results/cohort_manifest.csv`, `results/splits.csv`
- `results/master_audit_dice.csv`, `results/master_audit_dice_bce.csv`
- `results/calibration_curves_source.csv`, `results/stats_cluster_bootstrap.csv`, `results/stats_hypothesis_tests.csv`, `results/stats_failure_detection.csv`, `results/figure4_roc_source.csv`
- `results/manifest.json` (SHA-256 hashes, seeds, cohort counts, environment versions)
- `figures/fig1_dice_vs_signed_volume_error.png` (300 DPI)
- `figures/fig2_fp_fn_confidence_and_ece_gap.png` (300 DPI)
- `figures/fig3_boundary_stratified_calibration.png` (300 DPI)
- `figures/fig4_failure_detector_roc.png` (300 DPI)
- `RESULTS_SUMMARY.md` (empirical results traced exclusively to `results/*.csv`)
