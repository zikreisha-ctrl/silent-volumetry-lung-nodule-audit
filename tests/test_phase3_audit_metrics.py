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
    assert row["fp_peak_prob"] > row["fn_missed_peak_prob"]
    assert row["fp_vs_fn_peak_gap"] > 0.5
    assert row["na_reason"] == "none"
    assert row["tta_volume_variance"] > 0.0
    assert row["mc_dropout_volume_variance"] > 0.0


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
    assert math.isnan(row["fp_peak_prob"])
    assert math.isnan(row["fn_missed_peak_prob"])
    assert "no_fp_voxels" in row["na_reason"]
    assert "no_fn_voxels" in row["na_reason"]
