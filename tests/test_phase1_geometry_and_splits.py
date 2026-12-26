"""Phase 1 unit tests: physical geometry, signed EDT, metadata spacing, and zero patient leakage."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.splits import verify_zero_patient_leakage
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

    # Spot-check geometry formulas on actual saved crops
    for _, row in df.sample(n=min(20, len(df)), random_state=42).iterrows():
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


def test_patient_splits_zero_leakage_and_coverage() -> None:
    assert SPLIT_CSV.exists(), f"Missing {SPLIT_CSV}"
    split_df = pd.read_csv(SPLIT_CSV)
    manifest_df = pd.read_csv(MANIFEST_CSV)
    verify_zero_patient_leakage(split_df)
    assert set(split_df["nodule_id"]) == set(manifest_df["nodule_id"])
    assert set(split_df["split"].unique()) == {"train", "val", "test"}


def test_hard_download_caps_respected() -> None:
    assert ACQ_STATS_JSON.exists(), f"Missing {ACQ_STATS_JSON}"
    stats = json.loads(ACQ_STATS_JSON.read_text(encoding="utf-8"))
    assert stats["compressed_download_gb"] <= 15.0
    assert stats["total_disk_footprint_gb"] <= 40.0
