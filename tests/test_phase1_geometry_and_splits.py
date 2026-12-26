"""Phase 1 unit tests: physical geometry, signed EDT, metadata spacing, and zero patient leakage."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.lidc_acquire import parse_series_reader_annotations
from src.data.splits import (
    generate_patient_cv_folds,
    verify_zero_fold_leakage,
    verify_zero_patient_leakage,
)
from src.metrics.geometry import (
    assign_size_bin,
    compute_equivalent_diameter_mm,
    compute_physical_surface_area_mm2,
    compute_physical_volume_mm3,
    compute_signed_distance_mm,
    compute_surface_to_volume_ratio,
    validate_physical_spacing,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_CSV = REPO_ROOT / "results" / "cohort_manifest.csv"
SPLIT_CSV = REPO_ROOT / "results" / "splits.csv"
CV_FOLDS_CSV = REPO_ROOT / "results" / "cv_folds.csv"
ACQ_STATS_JSON = REPO_ROOT / "results" / "phase1_acquisition_stats.json"


def test_physical_volume_equals_voxel_count_times_spacing_product() -> None:
    mask = np.zeros((10, 12, 14), dtype=np.uint8)
    mask[2:5, 3:7, 4:9] = 1  # 3 * 4 * 5 = 60 voxels
    spacing = (2.5, 0.703125, 0.703125)
    expected = 60 * 2.5 * 0.703125 * 0.703125
    assert math.isclose(compute_physical_volume_mm3(mask, spacing), expected, rel_tol=1e-9)


def test_equivalent_spherical_diameter_formula() -> None:
    for r_mm in [2.5, 4.0, 7.5]:
        vol = (4.0 / 3.0) * math.pi * (r_mm**3)
        diam = compute_equivalent_diameter_mm(vol)
        assert math.isclose(diam, 2.0 * r_mm, rel_tol=1e-9)
    assert compute_equivalent_diameter_mm(0.0) == 0.0


def test_signed_distance_transform_uses_anisotropic_physical_spacing() -> None:
    mask = np.zeros((11, 11, 11), dtype=np.uint8)
    mask[5, 5, 5] = 1
    spacing = (2.5, 0.8, 0.6)  # strongly anisotropic (sz, sy, sx)
    sdf = compute_signed_distance_mm(mask, spacing)

    # Inside single foreground voxel: nearest background is 1 step along x (0.6 mm)
    assert sdf[5, 5, 5] < 0
    assert math.isclose(abs(float(sdf[5, 5, 5])), 0.6, rel_tol=1e-5)

    # Adjacent outside voxels along z, y, x must equal exact physical spacings
    assert math.isclose(float(sdf[6, 5, 5]), 2.5, rel_tol=1e-5)
    assert math.isclose(float(sdf[5, 6, 5]), 0.8, rel_tol=1e-5)
    assert math.isclose(float(sdf[5, 5, 6]), 0.6, rel_tol=1e-5)


def test_surface_area_and_svr_physical_units() -> None:
    mask = np.zeros((7, 7, 7), dtype=np.uint8)
    mask[3, 3, 3] = 1
    sz, sy, sx = 2.0, 0.5, 0.5
    area = compute_physical_surface_area_mm2(mask, (sz, sy, sx))
    expected_area = 2.0 * (sx * sy + sx * sz + sy * sz)
    assert math.isclose(area, expected_area, rel_tol=1e-9)
    svr = compute_surface_to_volume_ratio(mask, (sz, sy, sx))
    assert math.isclose(svr, expected_area / (sz * sy * sx), rel_tol=1e-9)


def test_spacing_validator_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        validate_physical_spacing((0.0, 0.7, 0.7))
    with pytest.raises(ValueError):
        validate_physical_spacing((-1.0, 0.7, 0.7))
    with pytest.raises(ValueError):
        validate_physical_spacing((float("nan"), 0.7, 0.7))


def test_leakage_detector_catches_simulated_patient_leakage() -> None:
    leaky = pd.DataFrame(
        [
            {"patient_id": "P001", "nodule_id": "N1", "split": "train", "size_bin": "<6mm"},
            {"patient_id": "P001", "nodule_id": "N2", "split": "test", "size_bin": "6-10mm"},
        ]
    )
    with pytest.raises(AssertionError, match="PATIENT LEAKAGE"):
        verify_zero_patient_leakage(leaky)


def test_five_fold_cv_zero_leakage_and_detector_catches_violations() -> None:
    """Verify rotating 5-fold CV assigns every patient to test in exactly 1 fold and detector catches violations."""
    synth_rows = []
    size_bins = ["<6mm", "6-10mm", ">10mm"]
    for i in range(25):
        pid = f"P{i:03d}"
        # Give some patients multiple nodules to verify patient-level grouping
        n_nod = 2 if (i % 3 == 0) else 1
        for j in range(n_nod):
            synth_rows.append(
                {
                    "patient_id": pid,
                    "nodule_id": f"{pid}_N{j + 1:02d}",
                    "size_bin": size_bins[(i + j) % 3],
                }
            )
    manifest = pd.DataFrame(synth_rows)
    folds_df = generate_patient_cv_folds(manifest, n_folds=5, seed=42)
    verify_zero_fold_leakage(folds_df)

    # Every patient must also appear in val exactly once under rotating 3/1/1 CV
    val_counts = folds_df[folds_df["split"] == "val"].groupby("patient_id")["fold"].nunique()
    assert (val_counts == 1).all()
    assert len(val_counts) == 25

    # Violation 1: duplicate patient in test across two folds
    bad_dup_test = folds_df.copy()
    mask_p0_f1 = (bad_dup_test["fold"] == 1) & (bad_dup_test["patient_id"] == "P000")
    bad_dup_test.loc[mask_p0_f1, "split"] = "test"
    with pytest.raises(AssertionError, match="FOLD LEAKAGE"):
        verify_zero_fold_leakage(bad_dup_test)

    # Violation 2: within-fold split overlap for a multi-nodule patient
    bad_within = folds_df.copy()
    idx_n1 = bad_within[(bad_within["fold"] == 0) & (bad_within["nodule_id"] == "P000_N01")].index[0]
    idx_n2 = bad_within[(bad_within["fold"] == 0) & (bad_within["nodule_id"] == "P000_N02")].index[0]
    bad_within.loc[idx_n1, "split"] = "train"
    bad_within.loc[idx_n2, "split"] = "val"
    with pytest.raises(AssertionError, match="PATIENT LEAKAGE"):
        verify_zero_fold_leakage(bad_within)


def test_polygon_inclusion_exclusion_radius_consistency() -> None:
    """Inclusion and exclusion polygons must use identical boundary-point radius handling."""
    # Exact identical inclusion and exclusion square -> should cancel out completely (0 voxels)
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
    <LidcReadMessage>
      <readingSession>
        <unblindedReadNodule>
          <noduleID>N1</noduleID>
          <characteristics><subtlety>3</subtlety></characteristics>
          <roi>
            <imageZposition>0.0</imageZposition>
            <inclusion>TRUE</inclusion>
            <edgeMap><xCoord>2</xCoord><yCoord>2</yCoord></edgeMap>
            <edgeMap><xCoord>8</xCoord><yCoord>2</yCoord></edgeMap>
            <edgeMap><xCoord>8</xCoord><yCoord>8</yCoord></edgeMap>
            <edgeMap><xCoord>2</xCoord><yCoord>8</yCoord></edgeMap>
          </roi>
          <roi>
            <imageZposition>0.0</imageZposition>
            <inclusion>FALSE</inclusion>
            <edgeMap><xCoord>2</xCoord><yCoord>2</yCoord></edgeMap>
            <edgeMap><xCoord>8</xCoord><yCoord>2</yCoord></edgeMap>
            <edgeMap><xCoord>8</xCoord><yCoord>8</yCoord></edgeMap>
            <edgeMap><xCoord>2</xCoord><yCoord>8</yCoord></edgeMap>
          </roi>
        </unblindedReadNodule>
      </readingSession>
    </LidcReadMessage>
    """
    annos = parse_series_reader_annotations(
        xml_files=[{"name": "test.xml", "text": xml_text}],
        z_positions=np.array([0.0], dtype=np.float64),
        height=16,
        width=16,
    )
    assert len(annos) == 0, "Identical inclusion and exclusion polygons must cancel identically."

    # Outer square [2, 10] minus inner hole [4, 8]
    xml_hole = """<?xml version="1.0" encoding="UTF-8"?>
    <LidcReadMessage>
      <readingSession>
        <unblindedReadNodule>
          <noduleID>N2</noduleID>
          <characteristics><subtlety>3</subtlety></characteristics>
          <roi>
            <imageZposition>0.0</imageZposition>
            <inclusion>TRUE</inclusion>
            <edgeMap><xCoord>2</xCoord><yCoord>2</yCoord></edgeMap>
            <edgeMap><xCoord>10</xCoord><yCoord>2</yCoord></edgeMap>
            <edgeMap><xCoord>10</xCoord><yCoord>10</yCoord></edgeMap>
            <edgeMap><xCoord>2</xCoord><yCoord>10</yCoord></edgeMap>
          </roi>
          <roi>
            <imageZposition>0.0</imageZposition>
            <inclusion>FALSE</inclusion>
            <edgeMap><xCoord>4</xCoord><yCoord>4</yCoord></edgeMap>
            <edgeMap><xCoord>8</xCoord><yCoord>4</yCoord></edgeMap>
            <edgeMap><xCoord>8</xCoord><yCoord>8</yCoord></edgeMap>
            <edgeMap><xCoord>4</xCoord><yCoord>8</yCoord></edgeMap>
          </roi>
        </unblindedReadNodule>
      </readingSession>
    </LidcReadMessage>
    """
    annos_hole = parse_series_reader_annotations(
        xml_files=[{"name": "test_hole.xml", "text": xml_hole}],
        z_positions=np.array([0.0], dtype=np.float64),
        height=16,
        width=16,
    )
    assert len(annos_hole) == 1
    y0, y1, x0, x1, m2d = annos_hole[0]["z_slices"][0]
    # Center (6, 6) inside exclusion hole must be False; ring point (3, 6) must be True
    assert not bool(m2d[6 - y0, 6 - x0])
    assert bool(m2d[6 - y0, 3 - x0])


def test_cohort_manifest_and_real_spacings() -> None:
    assert MANIFEST_CSV.exists(), f"Missing {MANIFEST_CSV}"
    df = pd.read_csv(MANIFEST_CSV)
    required_cols = {
        "patient_id",
        "nodule_id",
        "source_series_id",
        "size_bin",
        "spacing_x_mm",
        "spacing_y_mm",
        "spacing_z_mm",
        "mask_provenance",
        "volume_mm3",
        "equivalent_diameter_mm",
    }
    assert required_cols.issubset(df.columns)
    assert 250 <= len(df) <= 400, f"Cohort size {len(df)} outside [250, 400]"
    assert df["nodule_id"].is_unique

    # Verify all spacings positive, finite, and NOT all identically 1.0 (proving DICOM metadata source)
    for col in ("spacing_x_mm", "spacing_y_mm", "spacing_z_mm"):
        assert (df[col] > 0).all()
        assert df[col].notna().all()
    assert df["spacing_x_mm"].nunique() > 5, "spacing_x_mm suspiciously uniform; check metadata derivation."
    assert df["spacing_z_mm"].nunique() >= 3, "spacing_z_mm suspiciously uniform; check metadata derivation."

    # Verify consensus provenance never uses single-reader masks
    assert not df["mask_provenance"].str.contains("k1_", regex=False).any()
    assert (df["reader_count"] >= 3).all()

    # Spot-check geometry formulas on actual saved crops when locally acquired
    sample_df = df.sample(n=min(20, len(df)), random_state=42)
    crops_dir = REPO_ROOT / "data" / "processed" / "nodule_crops"
    if crops_dir.exists() and any(crops_dir.glob("*.npz")):
        for _, row in sample_df.iterrows():
            crop_path = REPO_ROOT / row["crop_path"]
            assert crop_path.exists(), f"Missing crop {crop_path}"
            npz = np.load(crop_path)
            mask = npz["mask_gt"]
            sz, sy, sx = [float(v) for v in npz["spacing_zyx_mm"]]
            assert math.isclose(sx, float(row["spacing_x_mm"]), rel_tol=1e-4)
            assert math.isclose(sy, float(row["spacing_y_mm"]), rel_tol=1e-4)
            assert math.isclose(sz, float(row["spacing_z_mm"]), rel_tol=1e-4)

            vol = compute_physical_volume_mm3(mask, (sz, sy, sx))
            diam = compute_equivalent_diameter_mm(vol)
            assert math.isclose(vol, float(row["volume_mm3"]), rel_tol=1e-3)
            assert math.isclose(diam, float(row["equivalent_diameter_mm"]), rel_tol=1e-3)
            assert assign_size_bin(diam) == row["size_bin"]


def test_patient_splits_and_cv_folds_zero_leakage_and_coverage() -> None:
    assert SPLIT_CSV.exists(), f"Missing {SPLIT_CSV}"
    split_df = pd.read_csv(SPLIT_CSV)
    manifest_df = pd.read_csv(MANIFEST_CSV)
    verify_zero_patient_leakage(split_df)
    assert set(split_df["nodule_id"]) == set(manifest_df["nodule_id"])
    assert set(split_df["split"].unique()) == {"train", "val", "test"}

    assert CV_FOLDS_CSV.exists(), f"Missing {CV_FOLDS_CSV}"
    folds_df = pd.read_csv(CV_FOLDS_CSV)
    verify_zero_fold_leakage(folds_df)
    assert folds_df["fold"].nunique() == 5
    test_only = folds_df[folds_df["split"] == "test"]
    assert len(test_only) == len(manifest_df) == 289
    assert test_only["patient_id"].nunique() == manifest_df["patient_id"].nunique() == 146


def test_hard_download_caps_respected() -> None:
    assert ACQ_STATS_JSON.exists(), f"Missing {ACQ_STATS_JSON}"
    stats = json.loads(ACQ_STATS_JSON.read_text(encoding="utf-8"))
    assert stats["compressed_download_gb"] <= 15.0
    assert stats["total_disk_footprint_gb"] <= 40.0
