# Phase 1 Acquisition Plan

**Project:** Silent Volumetry Failure and Asymmetric Confidence Inversion in High-Dice Lung Nodule Segmentation  
**Status:** Auto-approved under Phase 1 guardrails (all hard download caps verified prior to download)

---

## 1. Selected Public Dataset Source

| Field | Verified Value |
|---|---|
| **Dataset Name** | `tirandazdylan/lidc-nodule-slabs` (curated LIDC-IDRI nodule-slab subset) |
| **Source URL** | `https://huggingface.co/datasets/tirandazdylan/lidc-nodule-slabs` |
| **Upstream Origin** | NCI Imaging Data Commons (IDC v24, collection `lidc_idri`, DOI `10.7937/K9/TCIA.2015.LO9QL9SX`) and TCIA `LIDC-XML-only.zip` (MD5 `60cfcea1c1665a33c0d4225fb007de4e`) |
| **License** | CC BY 3.0 (public, non-gated, zero IRB/credentials required) |
| **Exact Files to Download** | `data/train-00000-of-00004.parquet` (247,431,120 B), `data/train-00001-of-00004.parquet` (258,502,556 B), `data/train-00002-of-00004.parquet` (240,661,991 B), `data/train-00003-of-00004.parquet` (246,816,567 B), `data/test-00000-of-00001.parquet` (122,992,649 B) |
| **Compressed Download Size** | **1,116,404,883 bytes (1.116 GB / 1.040 GiB)** |
| **Expected Extracted Footprint** | ~1.87 GB in-memory/streamed DICOM payloads -> **~0.4–1.5 GB** on disk as compressed 3D nodule NIfTI/NPZ crops + Parquet cache (~2.6 GB total footprint, never unpacking full raw DICOM archive) |
| **Source Coverage** | 150 LIDC-IDRI CT series across 149 unique patients, vendor-balanced across GE (45), SIEMENS (35), Philips (35), and TOSHIBA (35) |
| **Expected Consensus Nodule Count** | **289 consensus nodules** (`>= 3` radiologists) across 362 total nodule groups (target cohort: 250–400 nodules) |

### Alternatives Considered & Rejected
1. **Full raw TCIA LIDC-IDRI archive (~125 GB):** Explicitly prohibited by hard caps.
2. **Zenodo `LIDC-Hybrid-100` (DOI `10.5281/zenodo.19582717`):** 13.09 GB compressed `tar.gz` (only 100 subjects; dangerously close to the 15 GB compressed cap and risks exceeding 40 GB once extracted).
3. **`MedOtter/LIDC-IDRI` (full collection, 10,945 files):** Exceeds hard disk/download caps if pulled in full.

`tirandazdylan/lidc-nodule-slabs` is the smallest clean public LIDC-IDRI 3D slab release that preserves **byte-for-byte original DICOM slices** (for exact physical voxel spacing and Hounsfield Unit calibration) and **verbatim TCIA LIDC-IDRI XML annotations** (for exact multi-radiologist consensus mask reconstruction).

---

## 2. Hard Download Cap Verification

| Guardrail | Hard Limit | Planned Usage | Status |
|---|---|---|---|
| Full raw LIDC-IDRI (~125 GB) avoided | Must NOT download | Slab-only Parquet subset | **PASS** |
| Total compressed download | `<= 15.0 GB` | **1.12 GB** (7.4% of cap) | **PASS** |
| Total extracted disk footprint | `<= 40.0 GB` | **<= 3.0 GB** (< 7.5% of cap; raw DICOMs parsed in-memory from Parquet, only 3D nodule crops saved to disk) | **PASS** |
| Free / public / non-gated | Required | Public CC BY 3.0, anonymous HTTPS | **PASS** |

---

## 3. Multi-Radiologist Consensus Mask Provenance & Exact Reconstruction Rule

Single-reader masks are **never** silently substituted for consensus masks. Every ground-truth mask is reconstructed directly from the verbatim TCIA LIDC-IDRI `LidcReadMessage` XML files stored alongside each series:

1. **XML Deduplication & Corrections:**
   - Resubmitted correction files (`*-resubmitted*`, e.g., `161-resubmitted-correction-3-9-12.xml`) replace the original XML file of the same base name (`161.xml`).
   - Duplicate XML files with identical ordered `readingSession` payloads are deduplicated so no reader is double-counted.
2. **Reader Annotation Rasterization:**
   - Each `readingSession` represents one distinct radiologist reader.
   - Each `unblindedReadNodule` with a non-empty `characteristics` block and `>= 1` `roi` containing `>= 3` `edgeMap` vertices is rasterized onto its matching DICOM slice (`|ImagePositionPatient[2] - imageZposition| <= 0.01 mm`).
   - Inclusion polygons (`inclusion == TRUE`, `>= 3` points) are filled; exclusion polygons (`inclusion == FALSE`, `>= 3` points) are subtracted on the same slice.
3. **Nodule Grouping Across Readers:**
   - Annotations from distinct readers are linked if their 3D binary masks share at least one voxel (3D overlap connected components).
   - If the same reader has two annotations falling into the same component (known LIDC quirk, e.g., `LIDC-IDRI-0815`), that reader's annotations are unioned before voting so each distinct reader casts at most 1 vote per voxel.
4. **Consensus Rule (`mask_provenance = lidc_xml_50pct_consensus_ge3_readers`):**
   - Primary cohort includes all nodule groups annotated by **`K >= 3` distinct radiologists** (standard LIDC/LUNA16 multi-reader consensus criterion).
   - A voxel belongs to the 3D ground-truth consensus mask if and only if at least **`ceil(0.5 * K)`** distinct annotating readers included that voxel (i.e., `>= 2` of 3 readers, `>= 2` of 4 readers — matching `pylidc`'s 50% consensus level).
   - Any group whose 50% consensus mask is empty (`0` voxels) is excluded and logged.
   - If `K >= 3` yields fewer than 250 valid nodules after geometry/spacing QC, `K == 2` multi-radiologist nodules (requiring `2/2` agreement, strictly excluding single-reader `K == 1` nodules) will be documented explicitly under `mask_provenance = lidc_xml_100pct_consensus_2_readers`. Single-reader (`K == 1`) annotations are strictly excluded in all cases.

---

## 4. Physical Voxel Spacing & Hounsfield Unit Provenance

- **In-plane spacing (`spacing_x_mm`, `spacing_y_mm`):** Read directly from DICOM tag `(0028, 0030) PixelSpacing` (`[row_spacing_y, col_spacing_x]`) of every slice in the contiguous slab. Asserted strictly positive (`> 0`) and constant across all slices of the slab.
- **Through-plane spacing (`spacing_z_mm`):** Computed directly from adjacent DICOM `(0020, 0032) ImagePositionPatient[2]` differences (`median(diff(z_sorted))`) within the contiguous slice run containing the nodule. Asserted strictly positive (`> 0`) and uniform (`max |diff(z) - spacing_z| < 0.05 mm`). Never assumed isotropic `1.0 mm`.
- **Hounsfield Unit (HU) Calibration:** Raw DICOM pixel arrays are converted using per-slice DICOM `RescaleSlope` and `RescaleIntercept` (`HU = raw * slope + intercept`), properly handling vendor differences (GE/Siemens `-1024`, Philips `-1000`/`-1024`, Toshiba `0`).
- **Physical Volumetry Formulas:**
  - `volume_mm3 = N_fg_voxels * spacing_x_mm * spacing_y_mm * spacing_z_mm`
  - `equivalent_diameter_mm = (6 * volume_mm3 / pi) ** (1/3)`

---

## 5. Proposed Stratified Cohort & Patient-Level Splits

- **Target Cohort Size:** 250–400 multi-radiologist consensus nodules (expected ~280–289 from `K >= 3` across ~146 unique patients).
- **Clinical Size Bins (based on physical `equivalent_diameter_mm`):**
  - `<6mm`: `equivalent_diameter_mm < 6.0` (Fleischner low-risk / small indeterminate threshold)
  - `6-10mm`: `6.0 <= equivalent_diameter_mm <= 10.0` (critical indeterminate surveillance band where +/-15% to +/-25% volume errors alter clinical management)
  - `>10mm`: `equivalent_diameter_mm > 10.0` (high-suspicion / larger nodule band)
- **Patch Extraction Policy:**
  - Extract a 3D nodule-centered physical/voxel crop from the contiguous DICOM slab around each consensus nodule centroid, retaining native real physical spacing `(spacing_x_mm, spacing_y_mm, spacing_z_mm)` in both the manifest and per-nodule metadata/NIfTI affine headers.
  - Ensure sufficient spatial margin around the nodule for both segmentation context and 5 mm physical dilation foreground-ECE evaluation (recording exact crop bounds and slab-edge boundary flags if a slab terminates within 5 mm in z).
- **Patient-Level Split Strategy (Deterministic, Seed = 42):**
  - Group strictly by `patient_id` (zero patient overlap permitted across `train`, `val`, `test`).
  - Stratified patient-level allocation (~65% train / 15% val / 20% test, stratified by each patient's primary/rarest nodule `size_bin` so all three size bins are represented across all three splits).
  - Automated `pytest` leakage tests assert `train_patients ∩ val_patients = ∅`, `train_patients ∩ test_patients = ∅`, and `val_patients ∩ test_patients = ∅`.

---

## 6. Execution Authorization

All hard download caps (`1.12 GB <= 15 GB` compressed; `<= 3.0 GB <= 40 GB` extracted), consensus provenance rules, and physical spacing guarantees are verified. Proceeding immediately with Phase 1 data acquisition and geometry verification.
