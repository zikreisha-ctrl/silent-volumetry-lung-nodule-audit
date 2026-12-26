"""Phase 4 Statistical Audit & Publication-Grade 300-DPI Figure Generator.

Reads strictly from `results/master_audit_*.csv` and `results/calibration_curves_source.csv`.
Zero manually typed numbers anywhere in statistical tables or plotting code.
All summary metrics, patient-cluster bootstrap 95% CIs, and failure-detection AUROC/AUPRC
are reported strictly per loss arm (`dice` vs `dice_bce`) on out-of-fold test predictions
(no non-independent cross-arm stacking/pooling). Cross-arm comparisons use paired Wilcoxon
signed-rank tests and paired patient-cluster bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import mannwhitneyu, rankdata, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from src.utils.seeding import seed_everything


def patient_cluster_bootstrap_ci(
    df: pd.DataFrame,
    stat_fn: Callable[[Dict[str, np.ndarray]], float],
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    cols: Optional[List[str]] = None,
) -> Tuple[float, float, float, int]:
    """Patient-level cluster bootstrap 95% CI avoiding multi-nodule pseudoreplication (fast NumPy)."""
    use_cols = cols if cols is not None else [c for c in df.columns if c != "patient_id"]
    arrays: Dict[str, np.ndarray] = {c: df[c].to_numpy() for c in use_cols}
    point = float(stat_fn(arrays))
    pids = df["patient_id"].astype(str).to_numpy()
    patients = np.array(sorted(set(pids)))
    n_pat = len(patients)
    if n_pat < 2 or not math.isfinite(point):
        return point, float("nan"), float("nan"), n_pat

    pat_indices = [np.where(pids == p)[0] for p in patients]
    rng = np.random.default_rng(seed)
    boot_vals: List[float] = []
    for _ in range(n_resamples):
        sampled = rng.integers(0, n_pat, size=n_pat)
        idx = np.concatenate([pat_indices[i] for i in sampled])
        sub_arrays = {c: arr[idx] for c, arr in arrays.items()}
        v = float(stat_fn(sub_arrays))
        if math.isfinite(v):
            boot_vals.append(v)

    if len(boot_vals) < 20:
        return point, float("nan"), float("nan"), n_pat

    lo = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    return point, lo, hi, n_pat


def paired_patient_cluster_bootstrap_diff_ci(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    col: str,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float, int]:
    """Paired patient-level cluster bootstrap 95% CI for mean(arm_a[col] - arm_b[col])."""
    a_sorted = df_a.sort_values("nodule_id").reset_index(drop=True)
    b_sorted = df_b.sort_values("nodule_id").reset_index(drop=True)
    assert list(a_sorted["nodule_id"]) == list(b_sorted["nodule_id"]), "Paired nodule_id mismatch!"

    xa = a_sorted[col].to_numpy(dtype=np.float64)
    xb = b_sorted[col].to_numpy(dtype=np.float64)
    valid = np.isfinite(xa) & np.isfinite(xb)
    if not np.any(valid):
        return float("nan"), float("nan"), float("nan"), 0

    paired_df = pd.DataFrame(
        {
            "patient_id": a_sorted["patient_id"].astype(str).to_numpy()[valid],
            "_diff": (xa - xb)[valid],
        }
    )
    return patient_cluster_bootstrap_ci(
        paired_df,
        lambda d: float(np.mean(d["_diff"])),
        n_resamples=n_resamples,
        seed=seed,
        alpha=alpha,
        cols=["_diff"],
    )


def safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
    """Paired Wilcoxon signed-rank test on finite paired observations."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    n = int(len(xv))
    if n < 2:
        return float("nan"), float("nan"), n
    diff = xv - yv
    if np.allclose(diff, 0.0):
        return 0.0, 1.0, n
    res = wilcoxon(xv, yv, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue), n


def safe_mannwhitney(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int, int]:
    """Independent-group two-sided Mann-Whitney U test."""
    xv = x[np.isfinite(x)]
    yv = y[np.isfinite(y)]
    n1, n2 = int(len(xv)), int(len(yv))
    if n1 < 1 or n2 < 1:
        return float("nan"), float("nan"), n1, n2
    res = mannwhitneyu(xv, yv, alternative="two-sided")
    return float(res.statistic), float(res.pvalue), n1, n2


def run_cluster_bootstrap_summary(
    dfs: Dict[str, pd.DataFrame],
    n_resamples: int,
    seed: int,
) -> pd.DataFrame:
    """Compute per-arm patient-cluster bootstrap 95% CIs on strictly out-of-fold test predictions."""
    rows: List[Dict[str, Any]] = []

    def _safe_mean(col: str) -> Tuple[List[str], Callable[[Dict[str, np.ndarray]], float]]:
        def _fn(d: Dict[str, np.ndarray]) -> float:
            arr = d[col].astype(np.float64)
            m = np.isfinite(arr)
            return float(np.mean(arr[m])) if np.any(m) else float("nan")

        return [col], _fn

    def _safe_median(col: str) -> Tuple[List[str], Callable[[Dict[str, np.ndarray]], float]]:
        def _fn(d: Dict[str, np.ndarray]) -> float:
            arr = d[col].astype(np.float64)
            m = np.isfinite(arr)
            return float(np.median(arr[m])) if np.any(m) else float("nan")

        return [col], _fn

    def _sf_rate(flag_col: str) -> Tuple[List[str], Callable[[Dict[str, np.ndarray]], float]]:
        def _fn(d: Dict[str, np.ndarray]) -> float:
            hi = d["dice_ge_090"].astype(bool)
            if not np.any(hi):
                return float("nan")
            return float(np.mean(d[flag_col].astype(bool)[hi]))

        return ["dice_ge_090", flag_col], _fn

    metric_specs: List[Tuple[str, List[str], Callable[[Dict[str, np.ndarray]], float]]] = [
        ("mean_dice", *_safe_mean("dice")),
        ("median_dice", *_safe_median("dice")),
        ("frac_dice_ge_090", ["dice_ge_090"], lambda d: float(np.mean(d["dice_ge_090"].astype(bool)))),
        ("silent_fail_15_rate_given_dice_ge_090", *_sf_rate("silent_fail_15")),
        ("silent_fail_25_rate_given_dice_ge_090", *_sf_rate("silent_fail_25")),
        ("mean_signed_volume_error_pct", *_safe_mean("signed_volume_error_pct")),
        ("mean_abs_volume_error_pct", *_safe_mean("abs_volume_error_pct")),
        ("mean_global_ece", *_safe_mean("global_ece")),
        ("mean_foreground_ece", *_safe_mean("foreground_ece")),
        (
            "mean_fg_minus_global_ece",
            ["foreground_ece", "global_ece"],
            lambda d: float(np.mean(d["foreground_ece"].astype(np.float64) - d["global_ece"].astype(np.float64))),
        ),
        ("mean_fp_pred_conf_peak", *_safe_mean("fp_pred_conf_peak")),
        ("mean_fn_pred_conf_peak", *_safe_mean("fn_pred_conf_peak")),
        ("mean_fp_vs_fn_pred_conf_peak_gap", *_safe_mean("fp_vs_fn_pred_conf_peak_gap")),
        ("mean_fp_pred_conf_mean", *_safe_mean("fp_pred_conf_mean")),
        ("mean_fn_pred_conf_mean", *_safe_mean("fn_pred_conf_mean")),
        ("mean_fp_vs_fn_pred_conf_mean_gap", *_safe_mean("fp_vs_fn_pred_conf_mean_gap")),
        ("mean_missed_lesion_peak_fg_prob", *_safe_mean("missed_lesion_peak_fg_prob")),
        ("mean_boundary_0_1mm_ece", *_safe_mean("boundary_distance_bin_0_1mm_ece")),
        ("mean_boundary_1_2mm_ece", *_safe_mean("boundary_distance_bin_1_2mm_ece")),
        ("mean_boundary_2_5mm_ece", *_safe_mean("boundary_distance_bin_2_5mm_ece")),
        ("mean_boundary_gt5mm_ece", *_safe_mean("boundary_distance_bin_gt5mm_ece")),
        ("mean_tta_volume_rel_var", *_safe_mean("tta_volume_rel_var")),
        ("mean_mc_dropout_volume_rel_var", *_safe_mean("mc_dropout_volume_rel_var")),
    ]

    for arm, df_oof in dfs.items():
        for m_idx, (m_name, req_cols, fn) in enumerate(metric_specs):
            pt, lo, hi, n_pat = patient_cluster_bootstrap_ci(
                df_oof, fn, n_resamples=n_resamples, seed=seed + m_idx, cols=req_cols
            )
            rows.append(
                {
                    "arm": arm,
                    "eval_subset": "oof_test",
                    "metric": m_name,
                    "n_nodules": int(len(df_oof)),
                    "n_patients": n_pat,
                    "n_dice_ge_090": int((df_oof["dice_ge_090"] == True).sum()),  # noqa: E712
                    "estimate": round(pt, 6) if math.isfinite(pt) else float("nan"),
                    "ci95_low": round(lo, 6) if math.isfinite(lo) else float("nan"),
                    "ci95_high": round(hi, 6) if math.isfinite(hi) else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def run_hypothesis_tests(
    dfs: Dict[str, pd.DataFrame],
    n_resamples: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Run paired cross-arm (Wilcoxon + paired patient-cluster bootstrap) and within-arm tests."""
    rows: List[Dict[str, Any]] = []
    df_d = dfs["dice"].sort_values("nodule_id").reset_index(drop=True)
    df_b = dfs["dice_bce"].sort_values("nodule_id").reset_index(drop=True)
    assert list(df_d["nodule_id"]) == list(df_b["nodule_id"]), "Nodule ordering mismatch between arms!"

    # 1. Cross-arm paired Wilcoxon signed-rank + paired patient-cluster bootstrap 95% CI: Dice vs Dice+BCE
    paired_cols = [
        "dice",
        "abs_volume_error_pct",
        "signed_volume_error_pct",
        "global_ece",
        "foreground_ece",
        "fp_pred_conf_peak",
        "fn_pred_conf_peak",
        "fp_vs_fn_pred_conf_peak_gap",
        "fp_vs_fn_pred_conf_mean_gap",
        "boundary_distance_bin_0_1mm_ece",
        "boundary_shell_entropy",
        "tta_volume_rel_var",
        "mc_dropout_volume_rel_var",
    ]
    for c_idx, col in enumerate(paired_cols):
        x = df_d[col].to_numpy(dtype=np.float64)
        y = df_b[col].to_numpy(dtype=np.float64)
        stat, pval, n = safe_wilcoxon(x, y)
        mask = np.isfinite(x) & np.isfinite(y)
        mean_diff, diff_lo, diff_hi, _ = paired_patient_cluster_bootstrap_diff_ci(
            df_d, df_b, col=col, n_resamples=n_resamples, seed=seed + 500 + c_idx
        )
        rows.append(
            {
                "comparison": "dice_vs_dice_bce_paired",
                "arm": "dice_vs_dice_bce",
                "metric": col,
                "test_name": "Wilcoxon signed-rank + paired patient-cluster bootstrap",
                "n_group1": n,
                "n_group2": n,
                "median_group1": round(float(np.median(x[mask])), 6) if n > 0 else float("nan"),
                "median_group2": round(float(np.median(y[mask])), 6) if n > 0 else float("nan"),
                "median_diff": round(float(np.median(x[mask] - y[mask])), 6) if n > 0 else float("nan"),
                "paired_mean_diff": round(mean_diff, 6) if math.isfinite(mean_diff) else float("nan"),
                "paired_diff_ci95_low": round(diff_lo, 6) if math.isfinite(diff_lo) else float("nan"),
                "paired_diff_ci95_high": round(diff_hi, 6) if math.isfinite(diff_hi) else float("nan"),
                "statistic": round(stat, 4) if math.isfinite(stat) else float("nan"),
                "p_value": pval,
            }
        )

    # 2. Within-nodule paired Wilcoxon per arm: FP vs FN predicted-class error conf & ECE hierarchy
    for arm, df in dfs.items():
        for label, c1, c2 in [
            ("fp_pred_conf_peak_vs_fn_pred_conf_peak", "fp_pred_conf_peak", "fn_pred_conf_peak"),
            ("fp_pred_conf_mean_vs_fn_pred_conf_mean", "fp_pred_conf_mean", "fn_pred_conf_mean"),
            ("foreground_ece_vs_global_ece", "foreground_ece", "global_ece"),
            ("boundary_0_1mm_vs_foreground_ece", "boundary_distance_bin_0_1mm_ece", "foreground_ece"),
            ("boundary_0_1mm_vs_gt5mm_ece", "boundary_distance_bin_0_1mm_ece", "boundary_distance_bin_gt5mm_ece"),
        ]:
            x = df[c1].to_numpy(dtype=np.float64)
            y = df[c2].to_numpy(dtype=np.float64)
            stat, pval, n = safe_wilcoxon(x, y)
            mask = np.isfinite(x) & np.isfinite(y)
            rows.append(
                {
                    "comparison": label,
                    "arm": arm,
                    "metric": f"{c1} - {c2}",
                    "test_name": "Wilcoxon signed-rank (paired)",
                    "n_group1": n,
                    "n_group2": n,
                    "median_group1": round(float(np.median(x[mask])), 6) if n > 0 else float("nan"),
                    "median_group2": round(float(np.median(y[mask])), 6) if n > 0 else float("nan"),
                    "median_diff": round(float(np.median(x[mask] - y[mask])), 6) if n > 0 else float("nan"),
                    "paired_mean_diff": round(float(np.mean(x[mask] - y[mask])), 6) if n > 0 else float("nan"),
                    "paired_diff_ci95_low": float("nan"),
                    "paired_diff_ci95_high": float("nan"),
                    "statistic": round(stat, 4) if math.isfinite(stat) else float("nan"),
                    "p_value": pval,
                }
            )

        # 3. Independent-group Mann-Whitney U: <6mm vs >10mm size bins
        small = df[df["size_bin"] == "<6mm"]
        large = df[df["size_bin"] == ">10mm"]
        for col in ["abs_volume_error_pct", "foreground_ece", "dice"]:
            x = small[col].to_numpy(dtype=np.float64)
            y = large[col].to_numpy(dtype=np.float64)
            stat, pval, n1, n2 = safe_mannwhitney(x, y)
            rows.append(
                {
                    "comparison": "size_bin_<6mm_vs_>10mm",
                    "arm": arm,
                    "metric": col,
                    "test_name": "Mann-Whitney U (independent)",
                    "n_group1": n1,
                    "n_group2": n2,
                    "median_group1": round(float(np.nanmedian(x)), 6) if n1 > 0 else float("nan"),
                    "median_group2": round(float(np.nanmedian(y)), 6) if n2 > 0 else float("nan"),
                    "median_diff": (
                        round(float(np.nanmedian(x) - np.nanmedian(y)), 6) if (n1 > 0 and n2 > 0) else float("nan")
                    ),
                    "paired_mean_diff": float("nan"),
                    "paired_diff_ci95_low": float("nan"),
                    "paired_diff_ci95_high": float("nan"),
                    "statistic": round(stat, 4) if math.isfinite(stat) else float("nan"),
                    "p_value": pval,
                }
            )

    return pd.DataFrame(rows)


def run_failure_detection_audit(
    dfs: Dict[str, pd.DataFrame],
    n_resamples: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate AUROC and AUPRC strictly per loss arm (no non-independent arm pooling)."""
    predictors: List[Tuple[str, str, Callable[[pd.DataFrame], np.ndarray]]] = [
        (
            "native_mean_foreground_confidence",
            "1 - native_mean_fg_conf (baseline)",
            lambda d: 1.0 - d["native_mean_foreground_confidence"].to_numpy(dtype=np.float64),
        ),
        (
            "boundary_shell_entropy",
            "boundary_shell_entropy (+/-2mm GT)",
            lambda d: d["boundary_shell_entropy"].to_numpy(dtype=np.float64),
        ),
        (
            "pred_boundary_shell_entropy",
            "pred_boundary_shell_entropy (+/-2mm pred, GT-free)",
            lambda d: d["pred_boundary_shell_entropy"].to_numpy(dtype=np.float64),
        ),
        (
            "surface_to_volume_ratio",
            "surface_to_volume_ratio (mm^-1, pred)",
            lambda d: d["surface_to_volume_ratio"].to_numpy(dtype=np.float64),
        ),
        (
            "signed_boundary_shell_probability_asymmetry",
            "|signed_boundary_shell_prob_asymmetry|",
            lambda d: np.abs(d["signed_boundary_shell_probability_asymmetry"].to_numpy(dtype=np.float64)),
        ),
        (
            "tta_volume_rel_var",
            "tta_volume_rel_var (Var / Mean^2)",
            lambda d: d["tta_volume_rel_var"].to_numpy(dtype=np.float64),
        ),
        (
            "mc_dropout_volume_rel_var",
            "mc_dropout_volume_rel_var (Var / Mean^2)",
            lambda d: d["mc_dropout_volume_rel_var"].to_numpy(dtype=np.float64),
        ),
    ]

    det_rows: List[Dict[str, Any]] = []
    roc_rows: List[Dict[str, Any]] = []

    # Strictly per-arm evaluation only (no stacking/pooling of same nodules across arms)
    arm_sets: List[Tuple[str, pd.DataFrame]] = [
        ("dice", dfs["dice"]),
        ("dice_bce", dfs["dice_bce"]),
    ]

    for arm_label, df_arm in arm_sets:
        subsets = [
            ("dice_ge_090", df_arm[df_arm["dice_ge_090"] == True].copy(), "silent_fail_15"),  # noqa: E712
            ("dice_ge_090", df_arm[df_arm["dice_ge_090"] == True].copy(), "silent_fail_25"),  # noqa: E712
            ("dice_ge_085", df_arm[df_arm["dice"] >= 0.85].copy(), "abs_vol_err_gt_15"),
            ("all_oof_test", df_arm.copy(), "abs_vol_err_gt_15"),
        ]
        for sub_name, sub_df, target_name in subsets:
            if target_name == "abs_vol_err_gt_15":
                y_all = (sub_df["abs_volume_error_pct"] > 15.0).astype(int).to_numpy()
            else:
                y_all = (sub_df[target_name] == True).astype(int).to_numpy()  # noqa: E712

            for p_idx, (p_key, p_label, score_fn) in enumerate(predictors):
                scores_all = score_fn(sub_df)
                valid = np.isfinite(scores_all) & np.isfinite(y_all)
                sub_valid = sub_df.iloc[np.where(valid)[0]].copy()
                y_v = y_all[valid]
                s_v = scores_all[valid]
                n_total = int(len(y_v))
                n_pos = int(np.sum(y_v == 1))
                n_neg = int(np.sum(y_v == 0))

                if n_pos == 0 or n_neg == 0:
                    det_rows.append(
                        {
                            "arm": arm_label,
                            "subset": sub_name,
                            "target": target_name,
                            "predictor": p_key,
                            "predictor_label": p_label,
                            "n_total": n_total,
                            "n_pos": n_pos,
                            "n_neg": n_neg,
                            "auroc": float("nan"),
                            "auroc_ci95_low": float("nan"),
                            "auroc_ci95_high": float("nan"),
                            "auprc": float("nan"),
                            "auprc_ci95_low": float("nan"),
                            "auprc_ci95_high": float("nan"),
                            "na_reason": "single_class_in_subset",
                        }
                    )
                    continue

                sub_valid["_y"] = y_v.astype(np.int8)
                sub_valid["_s"] = s_v.astype(np.float64)

                def _auroc(d: Dict[str, np.ndarray]) -> float:
                    yv = d["_y"]
                    sv = d["_s"]
                    n_p = int(np.sum(yv == 1))
                    n_n = int(len(yv) - n_p)
                    if n_p == 0 or n_n == 0:
                        return float("nan")
                    ranks = rankdata(sv)
                    sum_pos_ranks = float(np.sum(ranks[yv == 1]))
                    return (sum_pos_ranks - n_p * (n_p + 1) / 2.0) / (n_p * n_n)

                def _auprc(d: Dict[str, np.ndarray]) -> float:
                    yv = d["_y"]
                    sv = d["_s"]
                    n_p = int(np.sum(yv == 1))
                    if n_p == 0 or n_p == len(yv):
                        return float("nan")
                    order = np.argsort(-sv, kind="mergesort")
                    y_sorted = yv[order]
                    s_sorted = sv[order]
                    distinct = np.where(np.diff(s_sorted) != 0)[0]
                    thresh_idx = np.r_[distinct, len(y_sorted) - 1]
                    tps = np.cumsum(y_sorted)[thresh_idx]
                    fps = (1 + thresh_idx) - tps
                    prec = tps / (tps + fps)
                    rec = tps / float(n_p)
                    rec_prev = np.r_[0.0, rec[:-1]]
                    return float(np.sum((rec - rec_prev) * prec))

                auroc_sk = float(roc_auc_score(y_v, s_v))
                auprc_sk = float(average_precision_score(y_v, s_v))

                auroc_pt, auroc_lo, auroc_hi, _ = patient_cluster_bootstrap_ci(
                    sub_valid, _auroc, n_resamples=n_resamples, seed=seed + 100 + p_idx, cols=["_y", "_s"]
                )
                auprc_pt, auprc_lo, auprc_hi, _ = patient_cluster_bootstrap_ci(
                    sub_valid, _auprc, n_resamples=n_resamples, seed=seed + 200 + p_idx, cols=["_y", "_s"]
                )
                assert abs(auroc_pt - auroc_sk) < 1e-6, f"AUROC mismatch: {auroc_pt} vs {auroc_sk}"
                assert abs(auprc_pt - auprc_sk) < 1e-6, f"AUPRC mismatch: {auprc_pt} vs {auprc_sk}"

                det_rows.append(
                    {
                        "arm": arm_label,
                        "subset": sub_name,
                        "target": target_name,
                        "predictor": p_key,
                        "predictor_label": p_label,
                        "n_total": n_total,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                        "auroc": round(auroc_pt, 4),
                        "auroc_ci95_low": round(auroc_lo, 4) if math.isfinite(auroc_lo) else float("nan"),
                        "auroc_ci95_high": round(auroc_hi, 4) if math.isfinite(auroc_hi) else float("nan"),
                        "auprc": round(auprc_pt, 4),
                        "auprc_ci95_low": round(auprc_lo, 4) if math.isfinite(auprc_lo) else float("nan"),
                        "auprc_ci95_high": round(auprc_hi, 4) if math.isfinite(auprc_hi) else float("nan"),
                        "na_reason": "none",
                    }
                )

                fpr, tpr, thr = roc_curve(y_v, s_v)
                for f_val, t_val, th_val in zip(fpr, tpr, thr):
                    roc_rows.append(
                        {
                            "arm": arm_label,
                            "subset": sub_name,
                            "target": target_name,
                            "predictor": p_key,
                            "predictor_label": p_label,
                            "n_total": n_total,
                            "n_pos": n_pos,
                            "auroc": round(auroc_pt, 4),
                            "auprc": round(auprc_pt, 4),
                            "fpr": round(float(f_val), 6),
                            "tpr": round(float(t_val), 6),
                            "threshold": round(float(th_val), 6) if math.isfinite(float(th_val)) else float("nan"),
                        }
                    )

    roc_columns = [
        "arm",
        "subset",
        "target",
        "predictor",
        "predictor_label",
        "n_total",
        "n_pos",
        "auroc",
        "auprc",
        "fpr",
        "tpr",
        "threshold",
    ]
    return pd.DataFrame(det_rows), pd.DataFrame(roc_rows, columns=roc_columns)


def _format_p(p: float) -> str:
    if not math.isfinite(p):
        return "p = NA"
    if p < 1e-4:
        return f"p = {p:.1e}"
    return f"p = {p:.4f}"


def _lookup_p(df_hyp: pd.DataFrame, arm: str, comparison: str) -> float:
    sub = df_hyp[(df_hyp["arm"] == arm) & (df_hyp["comparison"] == comparison)]
    if len(sub) == 0:
        return float("nan")
    return float(sub["p_value"].iloc[0])


def generate_figures(results_dir: Path, figures_dir: Path, fig_cfg: Dict[str, Any]) -> Dict[str, str]:
    """Generate exactly four 300-DPI publication figures reading ONLY from results/*.csv."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(fig_cfg["figures"]["dpi"])
    pal = fig_cfg["figures"]["palette"]
    fnames = fig_cfg["figures"]["filenames"]

    plt.rcParams.update(
        {
            "font.family": fig_cfg["figures"]["font_family"],
            "font.size": fig_cfg["figures"]["base_font_size"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    df_dice = pd.read_csv(results_dir / "master_audit_dice.csv")
    df_bce = pd.read_csv(results_dir / "master_audit_dice_bce.csv")
    df_calib = pd.read_csv(results_dir / "calibration_curves_source.csv")
    df_hyp = pd.read_csv(results_dir / "stats_hypothesis_tests.csv")
    df_roc = pd.read_csv(results_dir / "figure4_roc_source.csv")

    saved_paths: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Figure 1: Dice vs Signed Volume Error (%) with Silent-Failure Zone
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), sharey=True)
    for ax, (arm_title, df_a, color_main) in zip(
        axes,
        [
            ("Pure Dice Loss (Out-of-Fold Test)", df_dice, pal["dice"]),
            ("Dice + BCE Loss (Out-of-Fold Test)", df_bce, pal["dice_bce"]),
        ],
    ):
        ymax = max(55.0, float(np.nanpercentile(np.abs(df_a["signed_volume_error_pct"]), 98)) * 1.15)
        ax.axvspan(0.90, 1.01, color="#FADBD8", alpha=0.35, zorder=0, label="High-Dice zone (Dice >= 0.90)")
        ax.axhline(15.0, color=pal["silent_15"], linestyle="--", linewidth=1.2, label="±15% repeatability threshold")
        ax.axhline(-15.0, color=pal["silent_15"], linestyle="--", linewidth=1.2)
        ax.axhline(25.0, color=pal["silent_25"], linestyle=":", linewidth=1.3, label="±25% clinical growth threshold")
        ax.axhline(-25.0, color=pal["silent_25"], linestyle=":", linewidth=1.3)
        ax.axhline(0.0, color="#2C3E50", linestyle="-", linewidth=0.8, alpha=0.6)
        ax.axvline(0.90, color="#922B21", linestyle="-.", linewidth=1.1)

        normal = df_a[~df_a["silent_fail_15"]]
        sf15_only = df_a[df_a["silent_fail_15"] & (~df_a["silent_fail_25"])]
        sf25 = df_a[df_a["silent_fail_25"]]

        ax.scatter(
            normal["dice"],
            normal["signed_volume_error_pct"],
            c=color_main,
            alpha=0.62,
            s=38,
            edgecolors="white",
            linewidths=0.4,
            label=f"Other nodules (n={len(normal)})",
            zorder=2,
        )
        if len(sf15_only) > 0:
            ax.scatter(
                sf15_only["dice"],
                sf15_only["signed_volume_error_pct"],
                c=pal["silent_15"],
                marker="D",
                s=58,
                edgecolors="black",
                linewidths=0.7,
                label=f"Silent fail >15%–25% (n={len(sf15_only)})",
                zorder=4,
            )
        if len(sf25) > 0:
            ax.scatter(
                sf25["dice"],
                sf25["signed_volume_error_pct"],
                c=pal["silent_25"],
                marker="s",
                s=64,
                edgecolors="black",
                linewidths=0.8,
                label=f"Silent fail >25% (n={len(sf25)})",
                zorder=5,
            )

        n_tot = len(df_a)
        n_ge90 = int(df_a["dice_ge_090"].sum())
        n_sf15 = int(df_a["silent_fail_15"].sum())
        n_sf25 = int(df_a["silent_fail_25"].sum())
        r15 = (100.0 * n_sf15 / n_ge90) if n_ge90 > 0 else 0.0
        r25 = (100.0 * n_sf25 / n_ge90) if n_ge90 > 0 else 0.0

        stats_box = (
            f"OOF test n = {n_tot} nodules ({df_a['patient_id'].nunique()} pts)\n"
            f"Dice >= 0.90: {n_ge90}/{n_tot} ({100.0 * n_ge90 / max(1, n_tot):.1f}%)\n"
            f"Silent fail >15%: {n_sf15}/{n_ge90} ({r15:.1f}%)\n"
            f"Silent fail >25%: {n_sf25}/{n_ge90} ({r25:.1f}%)"
        )
        ax.text(
            0.03,
            0.97,
            stats_box,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BDC3C7", alpha=0.92),
        )
        ax.set_title(arm_title, fontweight="bold")
        ax.set_xlabel("3D Native Physical Dice Similarity Coefficient")
        ax.set_xlim(max(0.0, float(df_a["dice"].min()) - 0.05), 1.01)
        ax.set_ylim(-ymax, ymax)
        ax.legend(loc="lower left", fontsize=7.8, framealpha=0.9)

    axes[0].set_ylabel("Signed Physical Volume Error (%) = (V_pred - V_gt) / V_gt × 100")
    fig.suptitle("Figure 1: High-Dice Silent Volumetry Failure Across Controlled Loss Arms (5-Fold OOF)", fontsize=12.2, fontweight="bold")
    fig.text(
        0.5,
        0.01,
        "Source CSVs: results/master_audit_dice.csv & results/master_audit_dice_bce.csv (real native DICOM physical voxel spacing).",
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.95])
    p1 = figures_dir / fnames["fig1"]
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    saved_paths["fig1"] = str(p1)

    # ------------------------------------------------------------------
    # Figure 2: Predicted-Class FP vs FN Error Confidence ([0.5, 1.0]) &
    #           Global vs 5 mm Foreground vs 0-1 mm Boundary ECE
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6))
    rng_jit = np.random.default_rng(42)

    # Panel A: fp_pred_conf_peak vs fn_pred_conf_peak (both on [0.5, 1.0])
    ax_a = axes[0]
    positions = [1.0, 2.0, 3.5, 4.5]
    series_list = [
        df_dice["fp_pred_conf_peak"].dropna().to_numpy(dtype=np.float64),
        df_dice["fn_pred_conf_peak"].dropna().to_numpy(dtype=np.float64),
        df_bce["fp_pred_conf_peak"].dropna().to_numpy(dtype=np.float64),
        df_bce["fn_pred_conf_peak"].dropna().to_numpy(dtype=np.float64),
    ]
    colors_a = [pal["dice"], "#F1948A", pal["dice_bce"], "#85C1E9"]

    non_empty_pos = [p for p, s in zip(positions, series_list) if len(s) > 0]
    non_empty_ser = [s for s in series_list if len(s) > 0]
    non_empty_col = [c for c, s in zip(colors_a, series_list) if len(s) > 0]

    if non_empty_ser:
        bp = ax_a.boxplot(
            non_empty_ser,
            positions=non_empty_pos,
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="black", linewidth=1.6),
        )
        for patch, col in zip(bp["boxes"], non_empty_col):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        for pos, vals, col in zip(non_empty_pos, non_empty_ser, non_empty_col):
            jit = rng_jit.uniform(-0.14, 0.14, size=len(vals))
            ax_a.scatter(pos + jit, vals, color=col, alpha=0.55, s=18, edgecolors="#2C3E50", linewidths=0.3)

    ax_a.axhline(0.5, color="#555555", linestyle="--", linewidth=1.0, label="Decision threshold (0.50)")
    ax_a.set_xticks(positions)
    ax_a.set_xticklabels(
        [
            f"Dice\nFP Conf\nP(fg)\n(n={len(series_list[0])})",
            f"Dice\nFN Conf\n1-P(fg)\n(n={len(series_list[1])})",
            f"Dice+BCE\nFP Conf\nP(fg)\n(n={len(series_list[2])})",
            f"Dice+BCE\nFN Conf\n1-P(fg)\n(n={len(series_list[3])})",
        ],
        fontsize=8.2,
    )
    ax_a.set_ylabel("Predicted-Class Error Confidence (Peak in [0.5, 1.0])")
    ax_a.set_ylim(0.48, 1.08)
    ax_a.set_title("A. Predicted-Class Error Confidence: FP vs FN ([0.5, 1.0])", fontweight="bold")
    ax_a.legend(loc="lower right", fontsize=8.0, framealpha=0.9)

    p_d_fpfn = _lookup_p(df_hyp, "dice", "fp_pred_conf_peak_vs_fn_pred_conf_peak")
    p_b_fpfn = _lookup_p(df_hyp, "dice_bce", "fp_pred_conf_peak_vs_fn_pred_conf_peak")
    ax_a.text(1.5, 1.035, f"Wilcoxon {_format_p(p_d_fpfn)}", ha="center", fontsize=8.2, fontweight="bold")
    ax_a.text(4.0, 1.035, f"Wilcoxon {_format_p(p_b_fpfn)}", ha="center", fontsize=8.2, fontweight="bold")

    # Panel B: Global ECE vs 5 mm Foreground ECE vs 0-1 mm Boundary ECE
    ax_b = axes[1]
    pos_b = [1.0, 2.0, 3.0, 4.5, 5.5, 6.5]
    ece_series = [
        df_dice["global_ece"].dropna().to_numpy(dtype=np.float64),
        df_dice["foreground_ece"].dropna().to_numpy(dtype=np.float64),
        df_dice["boundary_distance_bin_0_1mm_ece"].dropna().to_numpy(dtype=np.float64),
        df_bce["global_ece"].dropna().to_numpy(dtype=np.float64),
        df_bce["foreground_ece"].dropna().to_numpy(dtype=np.float64),
        df_bce["boundary_distance_bin_0_1mm_ece"].dropna().to_numpy(dtype=np.float64),
    ]
    colors_b = ["#D5DBDB", "#F1948A", pal["dice"], "#D5DBDB", "#85C1E9", pal["dice_bce"]]

    nb_pos = [p for p, s in zip(pos_b, ece_series) if len(s) > 0]
    nb_ser = [s for s in ece_series if len(s) > 0]
    nb_col = [c for c, s in zip(colors_b, ece_series) if len(s) > 0]

    if nb_ser:
        bp_b = ax_b.boxplot(
            nb_ser,
            positions=nb_pos,
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="black", linewidth=1.6),
        )
        for patch, col in zip(bp_b["boxes"], nb_col):
            patch.set_facecolor(col)
            patch.set_alpha(0.8)
        for pos, vals, col in zip(nb_pos, nb_ser, nb_col):
            jit = rng_jit.uniform(-0.14, 0.14, size=len(vals))
            ax_b.scatter(pos + jit, vals, color=col, alpha=0.50, s=15, edgecolors="#2C3E50", linewidths=0.3)

    ax_b.set_xticks(pos_b)
    ax_b.set_xticklabels(
        [
            f"Dice\nGlobal\n(n={len(ece_series[0])})",
            f"Dice\n5mm FG\n(n={len(ece_series[1])})",
            f"Dice\n0–1mm Bnd\n(n={len(ece_series[2])})",
            f"Dice+BCE\nGlobal\n(n={len(ece_series[3])})",
            f"Dice+BCE\n5mm FG\n(n={len(ece_series[4])})",
            f"Dice+BCE\n0–1mm Bnd\n(n={len(ece_series[5])})",
        ],
        fontsize=8.0,
    )
    ax_b.set_ylabel("Expected Calibration Error (ECE)")
    ax_b.set_title("B. Calibration Collapse: Global vs 5 mm FG vs 0–1 mm Boundary ECE", fontweight="bold")

    p_d_ece = _lookup_p(df_hyp, "dice", "foreground_ece_vs_global_ece")
    p_b_ece = _lookup_p(df_hyp, "dice_bce", "foreground_ece_vs_global_ece")
    p_d_bnd = _lookup_p(df_hyp, "dice", "boundary_0_1mm_vs_foreground_ece")
    p_b_bnd = _lookup_p(df_hyp, "dice_bce", "boundary_0_1mm_vs_foreground_ece")
    max_ece = max((float(np.max(s)) for s in nb_ser), default=0.1)
    ymax_b = max(0.08, max_ece * 1.18)
    ax_b.set_ylim(-0.005, ymax_b)
    ax_b.text(
        2.0,
        ymax_b * 0.91,
        f"FG vs Global: {_format_p(p_d_ece)}\n0–1mm vs FG: {_format_p(p_d_bnd)}",
        ha="center",
        fontsize=7.6,
        fontweight="bold",
    )
    ax_b.text(
        5.5,
        ymax_b * 0.91,
        f"FG vs Global: {_format_p(p_b_ece)}\n0–1mm vs FG: {_format_p(p_b_bnd)}",
        ha="center",
        fontsize=7.6,
        fontweight="bold",
    )

    fig.suptitle(
        "Figure 2: Predicted-Class FP vs FN Error Confidence and Boundary Calibration Collapse",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Source CSVs: results/master_audit_dice.csv, results/master_audit_dice_bce.csv & results/stats_hypothesis_tests.csv (out-of-fold test).",
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.94])
    p2 = figures_dir / fnames["fig2"]
    fig.savefig(p2, dpi=dpi)
    plt.close(fig)
    saved_paths["fig2"] = str(p2)

    # ------------------------------------------------------------------
    # Figure 3: Boundary-Distance-Stratified Calibration Curves by Size Bin
    # ------------------------------------------------------------------
    size_bins = ["<6mm", "6-10mm", ">10mm"]
    dist_bins = [
        ("0_1mm", "0–1 mm (Boundary)", "#C0392B", "o"),
        ("1_2mm", "1–2 mm (Near)", "#E67E22", "s"),
        ("2_5mm", "2–5 mm (Perilesional)", "#2980B9", "^"),
        ("gt5mm", ">5 mm (Far BG)", "#27AE60", "v"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.2), sharex=True, sharey=True)
    for r_idx, (arm_key, arm_label) in enumerate([("dice", "Pure Dice"), ("dice_bce", "Dice + BCE")]):
        for c_idx, sbin in enumerate(size_bins):
            ax = axes[r_idx, c_idx]
            ax.plot([0, 1], [0, 1], linestyle="--", color="#7F8C8D", linewidth=1.0, label="Perfect calibration")
            sub_arm_s = df_calib[(df_calib["arm"] == arm_key) & (df_calib["size_bin"] == sbin)]
            n_nod = int(sub_arm_s["n_nodules"].iloc[0]) if len(sub_arm_s) > 0 else 0
            for d_key, d_lab, d_col, d_mk in dist_bins:
                sub = sub_arm_s[sub_arm_s["boundary_distance_bin"] == d_key].sort_values("mean_pred_prob")
                if len(sub) == 0:
                    continue
                ece_val = float(sub["pooled_ece"].iloc[0])
                ax.plot(
                    sub["mean_pred_prob"],
                    sub["empirical_pos_rate"],
                    marker=d_mk,
                    markersize=4.5,
                    linewidth=1.5,
                    color=d_col,
                    label=f"{d_lab} (ECE={ece_val:.3f})",
                )
            ax.set_title(f"{arm_label} | {sbin} (n={n_nod})", fontweight="bold", fontsize=10.0)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            leg_loc = "lower right" if sbin == ">10mm" else "upper left"
            ax.legend(loc=leg_loc, fontsize=7.2, framealpha=0.90)
            if r_idx == 1:
                ax.set_xlabel("Mean Predicted Probability")
            if c_idx == 0:
                ax.set_ylabel("Empirical Foreground Frequency")

    fig.suptitle(
        "Figure 3: Boundary-Distance-Stratified Calibration Curves by Nodule Size Bin (Physical 3D EDT)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Source CSV: results/calibration_curves_source.csv (computed in native physical mm via 3D Euclidean distance transform).",
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    p3 = figures_dir / fnames["fig3"]
    fig.savefig(p3, dpi=dpi)
    plt.close(fig)
    saved_paths["fig3"] = str(p3)

    # ------------------------------------------------------------------
    # Figure 4: Per-Arm ROC Curves Comparing Failure Detectors (Unpooled)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), sharey=True)
    det_palette = {
        "native_mean_foreground_confidence": ("#7F8C8D", "--", 2.0, "Native FG Conf (baseline)"),
        "boundary_shell_entropy": ("#C0392B", "-", 1.8, "GT Boundary-Shell Entropy (±2mm)"),
        "pred_boundary_shell_entropy": ("#E74C3C", "-.", 2.1, "Pred Boundary-Shell Entropy (GT-free)"),
        "surface_to_volume_ratio": ("#1F618D", "-", 1.8, "Surface-to-Volume Ratio"),
        "signed_boundary_shell_probability_asymmetry": ("#8E44AD", ":", 1.9, "|Boundary Shell Prob Asymmetry|"),
        "tta_volume_rel_var": ("#D68910", "-", 1.9, "TTA Vol. Rel. Var (Var/Mean²)"),
        "mc_dropout_volume_rel_var": ("#1E8449", "--", 2.1, "MC-Dropout Vol. Rel. Var (Var/Mean²)"),
    }

    panel_specs = [
        ("dice", "dice_ge_090", "silent_fail_15", "A. Pure Dice Arm (Dice >= 0.90, >15% Silent Fail)"),
        ("dice_bce", "dice_ge_090", "silent_fail_15", "B. Dice + BCE Arm (Dice >= 0.90, >15% Silent Fail)"),
    ]
    for ax, (arm_k, sub_k, tgt_k, panel_title) in zip(axes, panel_specs):
        sub_roc = (
            df_roc[(df_roc["arm"] == arm_k) & (df_roc["subset"] == sub_k) & (df_roc["target"] == tgt_k)]
            if len(df_roc) > 0
            else pd.DataFrame()
        )
        active_sub, active_tgt, active_title = sub_k, tgt_k, panel_title
        if len(sub_roc) == 0 and len(df_roc) > 0:
            active_sub = "dice_ge_085"
            active_tgt = "abs_vol_err_gt_15"
            sub_roc = df_roc[
                (df_roc["arm"] == arm_k) & (df_roc["subset"] == active_sub) & (df_roc["target"] == active_tgt)
            ]
            arm_short = "Pure Dice" if arm_k == "dice" else "Dice + BCE"
            n_ge90_arm = int((df_dice if arm_k == "dice" else df_bce)["dice_ge_090"].sum())
            active_title = (
                f"{arm_short}: High-Dice Sensitivity Band (Dice >= 0.85, >15% Err)\n"
                f"[Strict Dice >= 0.90 had single-class subset (n={n_ge90_arm})]"
            )
            if len(sub_roc) == 0:
                active_sub = "all_oof_test"
                sub_roc = df_roc[
                    (df_roc["arm"] == arm_k) & (df_roc["subset"] == active_sub) & (df_roc["target"] == active_tgt)
                ]
                active_title = f"{arm_short}: All OOF Test (>15% Vol Error)"

        ax.plot([0, 1], [0, 1], linestyle="--", color="#BDC3C7", linewidth=1.0, label="Chance (AUROC = 0.50)")
        n_tot = int(sub_roc["n_total"].iloc[0]) if len(sub_roc) > 0 else 0
        n_pos = int(sub_roc["n_pos"].iloc[0]) if len(sub_roc) > 0 else 0

        if len(sub_roc) > 0:
            for pred_key, (col, ls, lw, short_lab) in det_palette.items():
                p_roc = sub_roc[sub_roc["predictor"] == pred_key]
                if len(p_roc) == 0:
                    continue
                auc_v = float(p_roc["auroc"].iloc[0])
                ap_v = float(p_roc["auprc"].iloc[0])
                ax.plot(
                    p_roc["fpr"],
                    p_roc["tpr"],
                    color=col,
                    linestyle=ls,
                    linewidth=lw,
                    label=f"{short_lab} (AUC={auc_v:.2f}, AP={ap_v:.2f})",
                )
        else:
            ax.text(
                0.5,
                0.5,
                "Single-class subset\n(no ROC curve defined)",
                ha="center",
                va="center",
                fontsize=9.5,
                color="#7F8C8D",
            )

        ax.set_title(f"{active_title}\n[n={n_tot}, positives={n_pos}]", fontweight="bold", fontsize=9.8)
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        ax.legend(loc="lower right", fontsize=7.4, framealpha=0.92)

    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    fig.suptitle(
        "Figure 4: Detecting Volumetry Failures Separately Per Loss Arm — Native Confidence vs Boundary & Rel. Var. Predictors",
        fontsize=11.4,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Source CSVs: results/figure4_roc_source.csv & results/stats_failure_detection.csv (strictly per-arm OOF test; patient-cluster bootstrap CIs in table).",
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.94])
    p4 = figures_dir / fnames["fig4"]
    fig.savefig(p4, dpi=dpi)
    plt.close(fig)
    saved_paths["fig4"] = str(p4)

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 statistical audit and generate 300-DPI figures.")
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval_config.yaml"))
    parser.add_argument("--figure-config", type=Path, default=Path("configs/figure_config.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    with open(args.eval_config, "r", encoding="utf-8") as f:
        eval_cfg = yaml.safe_load(f)
    with open(args.figure_config, "r", encoding="utf-8") as f:
        fig_cfg = yaml.safe_load(f)

    seed = int(eval_cfg["statistics"]["bootstrap_seed"])
    n_resamples = int(eval_cfg["statistics"]["bootstrap_resamples"])
    seed_everything(seed)

    dfs = {
        "dice": pd.read_csv(args.results_dir / "master_audit_dice.csv"),
        "dice_bce": pd.read_csv(args.results_dir / "master_audit_dice_bce.csv"),
    }

    boot_df = run_cluster_bootstrap_summary(dfs, n_resamples=n_resamples, seed=seed)
    boot_csv = args.results_dir / "stats_cluster_bootstrap.csv"
    boot_df.to_csv(boot_csv, index=False)

    hyp_df = run_hypothesis_tests(dfs, n_resamples=n_resamples, seed=seed)
    hyp_csv = args.results_dir / "stats_hypothesis_tests.csv"
    hyp_df.to_csv(hyp_csv, index=False)

    det_df, roc_df = run_failure_detection_audit(dfs, n_resamples=n_resamples, seed=seed)
    det_csv = args.results_dir / "stats_failure_detection.csv"
    roc_csv = args.results_dir / "figure4_roc_source.csv"
    det_df.to_csv(det_csv, index=False)
    roc_df.to_csv(roc_csv, index=False)

    fig_paths = generate_figures(args.results_dir, args.figures_dir, fig_cfg)

    # Verify 300-DPI metadata on every saved figure
    from PIL import Image

    dpi_check = {}
    for k, fpath in fig_paths.items():
        with Image.open(fpath) as im:
            dpi_val = im.info.get("dpi", (0, 0))
            dpi_check[k] = {"path": fpath, "size_px": list(im.size), "dpi": [round(float(d), 1) for d in dpi_val]}
            assert round(float(dpi_val[0])) == 300 and round(float(dpi_val[1])) == 300, (
                f"Figure {fpath} is not 300 DPI: {dpi_val}"
            )

    out_summary = {
        "bootstrap_csv": str(boot_csv),
        "hypothesis_tests_csv": str(hyp_csv),
        "failure_detection_csv": str(det_csv),
        "figure4_roc_source_csv": str(roc_csv),
        "figures_verified_300dpi": dpi_check,
    }
    with open(args.results_dir / "phase4_stats_and_figures_summary.json", "w", encoding="utf-8") as sf:
        json.dump(out_summary, sf, indent=2)

    print(json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
