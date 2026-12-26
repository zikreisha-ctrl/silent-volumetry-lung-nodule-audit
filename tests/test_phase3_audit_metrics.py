"""Phase 3 unit tests for unified audit metrics (volumetry, ECE, FP/FN asymmetry, shell entropy, NA handling)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from src.metrics.audit_metrics import audit_single_nodule, compute_binary_ece

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_eval_cfg() -> dict:
    with open(REPO_ROOT / "configs" / "eval_config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_binary_ece_perfect_and_miscalibrated() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.uint8)
    p_perfect = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    ece_perf, _ = compute_binary_ece(p_perfect, y, n_bins=10)
    assert math.isclose(ece_perf, 0.0, abs_tol=1e-9)

    p_wrong = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    ece_wrong, _ = compute_binary_ece(p_wrong, y, n_bins=10)
    assert math.isclose(ece_wrong, 1.0, abs_tol=1e-9)


def test_high_dice_silent_volumetry_failure_and_fp_fn_inversion() -> None:
    """Construct an explicit physical 3D sphere with uniform outward bias: Dice >= 0.90 yet >15% volume error."""
    cfg = _load_eval_cfg()
    spacing = (1.0, 0.5, 0.5)  # anisotropic real spacing
    zz, yy, xx = np.meshgrid(
        (np.arange(24) - 11.5) * spacing[0],
        (np.arange(48) - 23.5) * spacing[1],
        (np.arange(48) - 23.5) * spacing[2],
        indexing="ij",
    )
    r = np.sqrt(zz**2 + yy**2 + xx**2)
    gt = (r <= 6.0).astype(np.uint8)

    # Uniform outward dilation to r <= 6.32 mm: volume ratio ~(6.32/6)^3 = 1.169 (+16.9%), Dice ~ 0.92
    # Plus one tiny missed core FN voxel with low probability 0.15, while FP ring has high prob 0.92
    prob = np.where(r <= 6.32, 0.92, 0.01).astype(np.float32)
    prob[11, 23, 23] = 0.15  # missed FN inside GT

    row, _ = audit_single_nodule(
        prob_map_native=prob,
        gt_mask_native=gt,
        spacing_zyx_mm=spacing,
        tta_volumes_mm3=np.array([1000.0, 1020.0, 990.0, 1010.0]),
        mc_volumes_mm3=np.array([1005.0, 995.0, 1015.0, 985.0, 1000.0, 1010.0, 990.0, 1002.0]),
        meta={
            "patient_id": "P_TEST",
            "nodule_id": "P_TEST_N01",
            "split": "test",
            "arm": "dice",
            "size_bin": ">10mm",
        },
        eval_cfg=cfg,
    )

    assert row["dice"] >= 0.90
    assert row["dice_ge_090"] is True
    assert row["signed_volume_error_pct"] > 15.0
    assert row["silent_fail_15"] is True
    assert row["foreground_ece"] > row["global_ece"]
    # Both predicted-class error confidences lie on [0.5, 1.0]: FP prob=0.92, FN bg_conf=1-0.15=0.85
    assert 0.5 <= row["fp_pred_conf_peak"] <= 1.0
    assert 0.5 <= row["fn_pred_conf_peak"] <= 1.0
    assert math.isclose(row["fp_pred_conf_peak"], 0.92, abs_tol=1e-4)
    assert math.isclose(row["fn_pred_conf_peak"], 0.85, abs_tol=1e-4)
    assert math.isclose(row["fp_vs_fn_pred_conf_peak_gap"], 0.07, abs_tol=1e-4)
    # Whole-lesion missed metric must be NaN with explicit na_reason when dice >= 0.10
    assert math.isnan(row["missed_lesion_peak_fg_prob"])
    assert "missed_lesion_peak_fg_prob:dice_ge_0.10" in row["na_reason"]
    assert row["tta_volume_rel_var"] > 0.0
    assert row["mc_dropout_volume_rel_var"] > 0.0


def test_fn_pred_conf_can_exceed_fp_pred_conf_non_tautologically() -> None:
    """Verify fn_pred_conf_peak uses (1 - prob) in [0.5, 1.0] and can exceed fp_pred_conf_peak."""
    cfg = _load_eval_cfg()
    spacing = (1.0, 0.7, 0.7)
    gt = np.zeros((16, 24, 24), dtype=np.uint8)
    gt[6:10, 9:15, 9:15] = 1

    # Predict mostly correctly with prob=0.90, but add:
    #  - FN voxels inside GT with prob = 0.02 -> predicted-class (background) confidence = 1 - 0.02 = 0.98
    #  - FP voxels outside GT with prob = 0.60 -> predicted-class (foreground) confidence = 0.60
    prob = np.where(gt == 1, 0.90, 0.01).astype(np.float32)
    prob[7:9, 10:12, 10:12] = 0.02  # FN region (bg confidence = 0.98)
    prob[2:4, 2:4, 2:4] = 0.60      # FP region (fg confidence = 0.60)

    row, _ = audit_single_nodule(
        prob_map_native=prob,
        gt_mask_native=gt,
        spacing_zyx_mm=spacing,
        tta_volumes_mm3=np.array([100.0, 102.0, 98.0, 100.0]),
        mc_volumes_mm3=np.array([100.0, 101.0, 99.0, 100.0]),
        meta={
            "patient_id": "P_NONTAUT",
            "nodule_id": "P_NONTAUT_N01",
            "fold": 0,
            "split": "test",
            "arm": "dice",
            "size_bin": "6-10mm",
        },
        eval_cfg=cfg,
    )

    assert 0.5 <= row["fp_pred_conf_peak"] <= 1.0
    assert 0.5 <= row["fn_pred_conf_peak"] <= 1.0
    assert math.isclose(row["fp_pred_conf_peak"], 0.60, abs_tol=1e-4)
    assert math.isclose(row["fn_pred_conf_peak"], 0.98, abs_tol=1e-4)
    assert row["fn_pred_conf_peak"] > row["fp_pred_conf_peak"]
    assert row["fp_vs_fn_pred_conf_peak_gap"] < 0.0
    assert math.isclose(row["fp_vs_fn_pred_conf_peak_gap"], -0.38, abs_tol=1e-4)


def test_missed_lesion_peak_fg_prob_only_for_whole_lesion_misses_untruncated() -> None:
    """When whole-lesion dice < 0.10, missed_lesion_peak_fg_prob takes max(prob[gt]) without truncating at 0.5."""
    cfg = _load_eval_cfg()
    spacing = (1.0, 0.7, 0.7)
    gt = np.zeros((16, 24, 24), dtype=np.uint8)
    gt[6:10, 9:15, 9:15] = 1  # 4 * 6 * 6 = 144 GT voxels

    # Almost completely missed lesion: 143 voxels at 0.05, 1 single voxel inside GT at 0.62 -> dice = 2/(144+1) = 0.0138 < 0.10
    prob = np.full(gt.shape, 0.01, dtype=np.float32)
    prob[gt == 1] = 0.05
    prob[7, 11, 11] = 0.62  # exceeds 0.5, verifying no truncation at 0.5

    row, _ = audit_single_nodule(
        prob_map_native=prob,
        gt_mask_native=gt,
        spacing_zyx_mm=spacing,
        tta_volumes_mm3=np.array([2.0, 2.5, 1.5, 2.0]),
        mc_volumes_mm3=np.array([2.0, 2.2, 1.8, 2.0]),
        meta={
            "patient_id": "P_MISS",
            "nodule_id": "P_MISS_N01",
            "fold": 0,
            "split": "test",
            "arm": "dice_bce",
            "size_bin": "<6mm",
        },
        eval_cfg=cfg,
    )
    assert row["dice"] < 0.10
    assert math.isclose(row["missed_lesion_peak_fg_prob"], 0.62, abs_tol=1e-4)
    assert "missed_lesion_peak_fg_prob" not in row["na_reason"]


def test_documented_na_reason_when_zero_fp_or_fn() -> None:
    cfg = _load_eval_cfg()
    spacing = (1.0, 0.7, 0.7)
    gt = np.zeros((16, 24, 24), dtype=np.uint8)
    gt[6:10, 9:15, 9:15] = 1
    prob = np.where(gt == 1, 0.95, 0.02).astype(np.float32)  # zero FP and zero FN

    row, _ = audit_single_nodule(
        prob_map_native=prob,
        gt_mask_native=gt,
        spacing_zyx_mm=spacing,
        tta_volumes_mm3=np.array([50.0, 50.0, 50.0, 50.0]),
        mc_volumes_mm3=np.array([50.0, 50.0, 50.0, 50.0]),
        meta={
            "patient_id": "P_PERF",
            "nodule_id": "P_PERF_N01",
            "split": "test",
            "arm": "dice_bce",
            "size_bin": "<6mm",
        },
        eval_cfg=cfg,
    )
    assert math.isnan(row["fp_pred_conf_peak"])
    assert math.isnan(row["fn_pred_conf_peak"])
    assert math.isnan(row["missed_lesion_peak_fg_prob"])
    assert "no_fp_voxels" in row["na_reason"]
    assert "no_fn_voxels" in row["na_reason"]
    assert "missed_lesion_peak_fg_prob:dice_ge_0.10" in row["na_reason"]


def test_hardware_provenance_and_audit_training_device_collection(tmp_path: Path) -> None:
    import json
    import torch

    from src.eval.audit_engine import _collect_training_hardware_provenance
    from src.utils.seeding import get_hardware_provenance

    hw = get_hardware_provenance()
    expected_name = str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "CPU"
    assert hw["device_name"] == expected_name
    assert hw["cuda_available"] is bool(torch.cuda.is_available())

    # Verify audit_engine collects deduplicated training device_name across both new & legacy metadata layouts
    f0 = tmp_path / "dice_unet3d" / "fold_0"
    f1 = tmp_path / "dice_unet3d" / "fold_1"
    f0.mkdir(parents=True)
    f1.mkdir(parents=True)
    (f0 / "run_metadata.json").write_text(json.dumps({"device_name": "NVIDIA L4"}), encoding="utf-8")
    (f1 / "run_metadata.json").write_text(
        json.dumps({"environment": {"hardware": {"device_name": "NVIDIA L4"}}}), encoding="utf-8"
    )
    assert _collect_training_hardware_provenance(tmp_path, arm="dice", arch="unet3d", smoke_test=False) == [
        "NVIDIA L4"
    ]

