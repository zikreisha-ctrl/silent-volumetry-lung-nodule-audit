"""Phase 4 unit tests: patient-level cluster bootstrap, paired Wilcoxon, and Mann-Whitney U helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.eval.stats_and_figures import (
    paired_patient_cluster_bootstrap_diff_ci,
    patient_cluster_bootstrap_ci,
    run_failure_detection_audit,
    safe_mannwhitney,
    safe_wilcoxon,
)


def test_patient_cluster_bootstrap_respects_patient_clusters() -> None:
    df = pd.DataFrame(
        {
            "patient_id": [f"P{i:02d}" for i in range(20) for _ in range(2)],
            "val": [float(i) / 20.0 for i in range(20) for _ in range(2)],
        }
    )
    pt, lo, hi, n_pat = patient_cluster_bootstrap_ci(
        df, lambda d: float(d["val"].mean()), n_resamples=400, seed=42, cols=["val"]
    )
    assert n_pat == 20
    assert lo < pt < hi
    assert math.isclose(pt, float(df["val"].mean()), rel_tol=1e-9)


def test_safe_wilcoxon_and_mannwhitney() -> None:
    x = np.array([0.9, 0.85, 0.92, 0.88, 0.91, 0.87, 0.93, 0.89])
    y = np.array([0.2, 0.25, 0.18, 0.22, 0.21, 0.19, 0.23, 0.20])
    stat_w, p_w, n_w = safe_wilcoxon(x, y)
    assert n_w == 8
    assert p_w < 0.01

    stat_u, p_u, n1, n2 = safe_mannwhitney(x, y)
    assert n1 == 8 and n2 == 8
    assert p_u < 0.001


def test_failure_detection_reports_strictly_per_arm_without_pooling() -> None:
    """Confirm pooled_both_arms is never emitted and renamed rel_var predictors are used."""
    rng = np.random.default_rng(7)
    n = 24

    def _make_arm(shift: float) -> pd.DataFrame:
        dice = np.linspace(0.75, 0.95, n)
        abs_err = np.where(np.arange(n) % 2 == 0, 20.0, 5.0)
        return pd.DataFrame(
            {
                "patient_id": [f"P{i // 2:02d}" for i in range(n)],
                "nodule_id": [f"N{i:02d}" for i in range(n)],
                "dice": dice,
                "dice_ge_090": dice >= 0.90,
                "abs_volume_error_pct": abs_err,
                "silent_fail_15": (dice >= 0.90) & (abs_err > 15.0),
                "silent_fail_25": (dice >= 0.90) & (abs_err > 25.0),
                "native_mean_foreground_confidence": np.clip(0.85 + rng.normal(0, 0.05, n), 0.5, 0.99),
                "boundary_shell_entropy": np.clip(0.2 + shift + rng.normal(0, 0.05, n), 0.01, 0.69),
                "pred_boundary_shell_entropy": np.clip(0.2 + shift + rng.normal(0, 0.05, n), 0.01, 0.69),
                "surface_to_volume_ratio": np.clip(0.5 + rng.normal(0, 0.1, n), 0.1, 2.0),
                "signed_boundary_shell_probability_asymmetry": rng.normal(0, 0.1, n),
                "tta_volume_rel_var": np.abs(rng.normal(0.01, 0.005, n)),
                "mc_dropout_volume_rel_var": np.abs(rng.normal(0.01, 0.005, n)),
            }
        )

    dfs = {"dice": _make_arm(0.0), "dice_bce": _make_arm(0.05)}
    det_df, roc_df = run_failure_detection_audit(dfs, n_resamples=100, seed=42)

    assert set(det_df["arm"].unique()) == {"dice", "dice_bce"}
    assert "pooled_both_arms" not in set(det_df["arm"].unique())
    assert set(roc_df["arm"].unique()) == {"dice", "dice_bce"}
    assert "tta_volume_rel_var" in set(det_df["predictor"].unique())
    assert "mc_dropout_volume_rel_var" in set(det_df["predictor"].unique())
    assert "tta_volume_variance" not in set(det_df["predictor"].unique())
    assert "mc_dropout_volume_variance" not in set(det_df["predictor"].unique())

    pt, lo, hi, n_pat = paired_patient_cluster_bootstrap_diff_ci(
        dfs["dice"], dfs["dice_bce"], col="boundary_shell_entropy", n_resamples=200, seed=42
    )
    assert n_pat == 12
    assert lo < pt < hi
