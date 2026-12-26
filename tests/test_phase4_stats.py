"""Phase 4 unit tests: patient-level cluster bootstrap, paired Wilcoxon, and Mann-Whitney U helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.eval.stats_and_figures import (
    patient_cluster_bootstrap_ci,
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
