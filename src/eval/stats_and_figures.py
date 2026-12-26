"""Phase 4 Statistical Audit & Publication-Grade 300-DPI Figure Generator.

Reads strictly from `results/master_audit_*.csv` and `results/calibration_curves_source.csv`.
Zero manually typed numbers anywhere in statistical tables or plotting code.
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
from scipy.stats import mannwhitneyu, wilcoxon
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
        ("mean_fp_peak_prob", *_safe_mean("fp_peak_prob")),
        ("mean_fn_missed_peak_prob", *_safe_mean("fn_missed_peak_prob")),
        ("mean_fp_vs_fn_peak_gap", *_safe_mean("fp_vs_fn_peak_gap")),
        ("mean_fp_mean_prob", *_safe_mean("fp_mean_prob")),
        ("mean_fn_missed_mean_prob", *_safe_mean("fn_missed_mean_prob")),
        ("mean_fp_vs_fn_mean_gap", *_safe_mean("fp_vs_fn_mean_gap")),
        ("mean_boundary_0_1mm_ece", *_safe_mean("boundary_distance_bin_0_1mm_ece")),
        ("mean_boundary_1_2mm_ece", *_safe_mean("boundary_distance_bin_1_2mm_ece")),
        ("mean_boundary_2_5mm_ece", *_safe_mean("boundary_distance_bin_2_5mm_ece")),
        ("mean_boundary_gt5mm_ece", *_safe_mean("boundary_distance_bin_gt5mm_ece")),
    ]

    for arm, df_full in dfs.items():
        subsets = [("heldout_val_test", df_full), ("strict_test_only", df_full[df_full["split"] == "test"])]
        for sub_name, sub_df in subsets:
            for m_idx, (m_name, req_cols, fn) in enumerate(metric_specs):
                pt, lo, hi, n_pat = patient_cluster_bootstrap_ci(
                    sub_df, fn, n_resamples=n_resamples, seed=seed + m_idx, cols=req_cols
                )
                rows.append(
                    {
                        "arm": arm,
                        "eval_subset": sub_name,
                        "metric": m_name,
                        "n_nodules": int(len(sub_df)),
                        "n_patients": n_pat,
                        "n_dice_ge_090": int((sub_df["dice_ge_090"] == True).sum()),  # noqa: E712
                        "estimate": round(pt, 6) if math.isfinite(pt) else float("nan"),
                        "ci95_low": round(lo, 6) if math.isfinite(lo) else float("nan"),
                        "ci95_high": round(hi, 6) if math.isfinite(hi) else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def run_hypothesis_tests(dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    df_d = dfs["dice"].sort_values("nodule_id").reset_index(drop=True)
    df_b = dfs["dice_bce"].sort_values("nodule_id").reset_index(drop=True)
    assert list(df_d["nodule_id"]) == list(df_b["nodule_id"]), "Nodule ordering mismatch between arms!"

    # 1. Paired Wilcoxon signed-rank: Dice vs Dice+BCE per nodule
    paired_cols = [
        "dice",
        "abs_volume_error_pct",
        "signed_volume_error_pct",
        "global_ece",
        "foreground_ece",
        "fp_peak_prob",
        "fn_missed_peak_prob",
        "fp_vs_fn_peak_gap",
        "fp_vs_fn_mean_gap",
        "boundary_distance_bin_0_1mm_ece",
        "boundary_shell_entropy",
    ]
    for col in paired_cols:
        x = df_d[col].to_numpy(dtype=np.float64)
        y = df_b[col].to_numpy(dtype=np.float64)
        stat, pval, n = safe_wilcoxon(x, y)
        mask = np.isfinite(x) & np.isfinite(y)
        rows.append(
            {
                "comparison": "dice_vs_dice_bce_paired",
                "arm": "dice_vs_dice_bce",
                "metric": col,
                "test_name": "Wilcoxon signed-rank (paired)",
                "n_group1": n,
                "n_group2": n,
                "median_group1": round(float(np.median(x[mask])), 6) if n > 0 else float("nan"),
                "median_group2": round(float(np.median(y[mask])), 6) if n > 0 else float("nan"),
                "median_diff": round(float(np.median(x[mask] - y[mask])), 6) if n > 0 else float("nan"),
                "statistic": round(stat, 4) if math.isfinite(stat) else float("nan"),
                "p_value": pval,
            }
        )

    # 2. Within-nodule paired Wilcoxon: FP vs FN confidence AND Foreground vs Global ECE
    for arm, df in dfs.items():
        for label, c1, c2 in [
            ("fp_peak_vs_fn_missed_peak", "fp_peak_prob", "fn_missed_peak_prob"),
            ("fp_mean_vs_fn_missed_mean", "fp_mean_prob", "fn_missed_mean_prob"),
            ("foreground_ece_vs_global_ece", "foreground_ece", "global_ece"),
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
                    "median_diff": round(float(np.nanmedian(x) - np.nanmedian(y)), 6) if (n1 > 0 and n2 > 0) else float("nan"),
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
    """Evaluate AUROC and AUPRC of native confidence vs boundary-aware / variance predictors."""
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
            "tta_volume_variance",
            "tta_volume_variance (relative)",
            lambda d: d["tta_volume_variance"].to_numpy(dtype=np.float64),
        ),
        (
            "mc_dropout_volume_variance",
            "mc_dropout_volume_variance (relative)",
            lambda d: d["mc_dropout_volume_variance"].to_numpy(dtype=np.float64),
        ),
    ]

    det_rows: List[Dict[str, Any]] = []
    roc_rows: List[Dict[str, Any]] = []

    arm_sets: List[Tuple[str, pd.DataFrame]] = [
        ("dice", dfs["dice"]),
        ("dice_bce", dfs["dice_bce"]),
        ("pooled_both_arms", pd.concat([dfs["dice"], dfs["dice_bce"]], ignore_index=True)),
    ]

    for arm_label, df_arm in arm_sets:
        subsets = [
            ("dice_ge_090", df_arm[df_arm["dice_ge_090"] == True].copy(), "silent_fail_15"),  # noqa: E712
            ("dice_ge_090", df_arm[df_arm["dice_ge_090"] == True].copy(), "silent_fail_25"),  # noqa: E712
            ("dice_ge_085", df_arm[df_arm["dice"] >= 0.85].copy(), "abs_vol_err_gt_15"),
            ("all_heldout", df_arm.copy(), "abs_vol_err_gt_15"),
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

                from scipy.stats import rankdata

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

                # Point estimates cross-checked against sklearn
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

    return pd.DataFrame(det_rows), pd.DataFrame(roc_rows)


def _format_p(p: float) -> str:
    if not math.isfinite(p):
        return "p = NA"
    if p < 1e-4:
        return f"p = {p:.1e}"
    return f"p = {p:.4f}"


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
    df_det = pd.read_csv(results_dir / "stats_failure_detection.csv")
    df_roc = pd.read_csv(results_dir / "figure4_roc_source.csv")

    saved_paths: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Figure 1: Dice vs Signed Volume Error (%) with Silent-Failure Zone
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), sharey=True)
    for ax, (arm_title, df_a, color_main) in zip(
        axes,
        [
            ("Pure Dice Loss (Primary Audit Arm)", df_dice, pal["dice"]),
            ("Dice + BCE Loss (Calibration Control)", df_bce, pal["dice_bce"]),
        ],
    ):
        # Shaded high-Dice silent-failure zone (Dice >= 0.90, |err| > 15%)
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
            f"n = {n_tot} nodules ({df_a['patient_id'].nunique()} pts)\n"
            f"Dice >= 0.90: {n_ge90}/{n_tot} ({100.0 * n_ge90 / n_tot:.1f}%)\n"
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
    fig.suptitle("Figure 1: High-Dice Silent Volumetry Failure Across Controlled Loss Arms", fontsize=12.5, fontweight="bold")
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
    # Figure 2: FP-Peak vs FN-Missed Confidence & Global vs Foreground ECE Gap
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4))

    # Panel A: FP peak vs FN missed peak distributions
    ax_a = axes[0]
    positions = [1, 2, 3.5, 4.5]
    series_list = [
        df_dice["fp_peak_prob"].dropna().to_numpy(),
        df_dice["fn_missed_peak_prob"].dropna().to_numpy(),
        df_bce["fp_peak_prob"].dropna().to_numpy(),
        df_bce["fn_missed_peak_prob"].dropna().to_numpy(),
    ]
    colors_a = [pal["dice"], "#F1948A", pal["dice_bce"], "#85C1E9"]
    bp = ax_a.boxplot(
        series_list,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.6),
    )
    for patch, col in zip(bp["boxes"], colors_a):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    rng_jit = np.random.default_rng(42)
    for pos, vals, col in zip(positions, series_list, colors_a):
        jit = rng_jit.uniform(-0.14, 0.14, size=len(vals))
        ax_a.scatter(pos + jit, vals, color=col, alpha=0.55, s=18, edgecolors="#2C3E50", linewidths=0.3)

    ax_a.axhline(0.5, color="#555555", linestyle="--", linewidth=1.0, label="Decision threshold (0.5)")
    ax_a.set_xticks(positions)
    ax_a.set_xticklabels(
        [
            f"Dice\nFP Peak\n(n={len(series_list[0])})",
            f"Dice\nFN Missed\n(n={len(series_list[1])})",
            f"Dice+BCE\nFP Peak\n(n={len(series_list[2])})",
            f"Dice+BCE\nFN Missed\n(n={len(series_list[3])})",
        ],
        fontsize=8.5,
    )
    ax_a.set_ylabel("Connected-Component Peak Predicted Probability")
    ax_a.set_ylim(-0.02, 1.12)
    ax_a.set_title("A. Asymmetric Boundary Confidence Inversion (FP vs FN)", fontweight="bold")

    p_d_fpfn = float(
        df_hyp[(df_hyp["arm"] == "dice") & (df_hyp["comparison"] == "fp_peak_vs_fn_missed_peak")]["p_value"].iloc[0]
    )
    p_b_fpfn = float(
        df_hyp[(df_hyp["arm"] == "dice_bce") & (df_hyp["comparison"] == "fp_peak_vs_fn_missed_peak")]["p_value"].iloc[0]
    )
    ax_a.text(1.5, 1.04, f"Wilcoxon {_format_p(p_d_fpfn)}", ha="center", fontsize=8.3, fontweight="bold")
    ax_a.text(4.0, 1.04, f"Wilcoxon {_format_p(p_b_fpfn)}", ha="center", fontsize=8.3, fontweight="bold")

    # Panel B: Global ECE vs 5mm Foreground-ROI ECE
    ax_b = axes[1]
    pos_b = [1, 2, 3.5, 4.5]
    ece_series = [
        df_dice["global_ece"].to_numpy(),
        df_dice["foreground_ece"].to_numpy(),
        df_bce["global_ece"].to_numpy(),
        df_bce["foreground_ece"].to_numpy(),
    ]
    colors_b = ["#D5DBDB", pal["dice"], "#D5DBDB", pal["dice_bce"]]
    bp_b = ax_b.boxplot(
        ece_series,
        positions=pos_b,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.6),
    )
    for patch, col in zip(bp_b["boxes"], colors_b):
        patch.set_facecolor(col)
        patch.set_alpha(0.8)
    for pos, vals, col in zip(pos_b, ece_series, colors_b):
        jit = rng_jit.uniform(-0.14, 0.14, size=len(vals))
        ax_b.scatter(pos + jit, vals, color=col, alpha=0.55, s=18, edgecolors="#2C3E50", linewidths=0.3)

    ax_b.set_xticks(pos_b)
    ax_b.set_xticklabels(
        [
            f"Dice\nGlobal ECE\n(n={len(df_dice)})",
            f"Dice\n5mm FG ECE\n(n={len(df_dice)})",
            f"Dice+BCE\nGlobal ECE\n(n={len(df_bce)})",
            f"Dice+BCE\n5mm FG ECE\n(n={len(df_bce)})",
        ],
        fontsize=8.5,
    )
    ax_b.set_ylabel("Expected Calibration Error (ECE)")
    ax_b.set_title("B. Background Masking: Global vs 5 mm Foreground ECE", fontweight="bold")

    p_d_ece = float(
        df_hyp[(df_hyp["arm"] == "dice") & (df_hyp["comparison"] == "foreground_ece_vs_global_ece")]["p_value"].iloc[0]
    )
    p_b_ece = float(
        df_hyp[(df_hyp["arm"] == "dice_bce") & (df_hyp["comparison"] == "foreground_ece_vs_global_ece")]["p_value"].iloc[0]
    )
    ymax_b = max(float(df_dice["foreground_ece"].max()), float(df_bce["foreground_ece"].max())) * 1.15
    ax_b.set_ylim(-0.005, max(0.05, ymax_b))
    ax_b.text(1.5, ymax_b * 0.93, f"Wilcoxon {_format_p(p_d_ece)}", ha="center", fontsize=8.3, fontweight="bold")
    ax_b.text(4.0, ymax_b * 0.93, f"Wilcoxon {_format_p(p_b_ece)}", ha="center", fontsize=8.3, fontweight="bold")

    fig.suptitle(
        "Figure 2: Asymmetric Boundary Confidence Inversion and Global-vs-Foreground Calibration Collapse",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Source CSVs: results/master_audit_dice.csv, results/master_audit_dice_bce.csv & results/stats_hypothesis_tests.csv.",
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
    # Figure 4: ROC Curves Comparing Failure Detectors on High-Dice Cases
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), sharey=True)
    det_palette = {
        "native_mean_foreground_confidence": ("#7F8C8D", "--", 2.0, "Native FG Conf (baseline)"),
        "boundary_shell_entropy": ("#C0392B", "-", 1.8, "GT Boundary-Shell Entropy (±2mm)"),
        "pred_boundary_shell_entropy": ("#E74C3C", "-.", 2.1, "Pred Boundary-Shell Entropy (GT-free)"),
        "surface_to_volume_ratio": ("#1F618D", "-", 1.8, "Surface-to-Volume Ratio"),
        "signed_boundary_shell_probability_asymmetry": ("#8E44AD", ":", 1.9, "|Boundary Shell Prob Asymmetry|"),
        "tta_volume_variance": ("#D68910", "-", 1.9, "TTA Volume Variance"),
        "mc_dropout_volume_variance": ("#1E8449", "--", 2.1, "MC-Dropout Volume Variance"),
    }

    panel_specs = [
        ("dice", "dice_ge_090", "silent_fail_15", "A. Pure Dice Arm (Dice >= 0.90, >15% Silent Fail)"),
        ("dice_bce", "dice_ge_090", "silent_fail_15", "B. Dice + BCE Arm (Dice >= 0.90, >15% Silent Fail)"),
    ]
    # If an individual arm has 0 silent failures at >15% among Dice >= 0.90, fall back transparently to
    # all_heldout >15% volume error on that panel and clearly state the exact subset in the title.
    for ax, (arm_k, sub_k, tgt_k, panel_title) in zip(axes, panel_specs):
        sub_roc = df_roc[(df_roc["arm"] == arm_k) & (df_roc["subset"] == sub_k) & (df_roc["target"] == tgt_k)]
        active_sub, active_tgt, active_title = sub_k, tgt_k, panel_title
        if len(sub_roc) == 0:
            active_sub = "dice_ge_085"
            active_tgt = "abs_vol_err_gt_15"
            sub_roc = df_roc[
                (df_roc["arm"] == arm_k) & (df_roc["subset"] == active_sub) & (df_roc["target"] == active_tgt)
            ]
            arm_short = "Pure Dice" if arm_k == "dice" else "Dice + BCE"
            n_ge90_arm = int((df_dice if arm_k == "dice" else df_bce)["dice_ge_090"].sum())
            active_title = (
                f"{arm_short}: High-Dice Sensitivity Band (Dice >= 0.85, >15% Err)\n"
                f"[Strict Dice >= 0.90 had 0/{n_ge90_arm} >15% failures]"
            )
            if len(sub_roc) == 0:
                active_sub = "all_heldout"
                sub_roc = df_roc[
                    (df_roc["arm"] == arm_k) & (df_roc["subset"] == active_sub) & (df_roc["target"] == active_tgt)
                ]
                active_title = f"{arm_short}: All Held-Out (>15% Vol Error)"

        ax.plot([0, 1], [0, 1], linestyle="--", color="#BDC3C7", linewidth=1.0, label="Chance (AUROC = 0.50)")
        n_tot = int(sub_roc["n_total"].iloc[0]) if len(sub_roc) > 0 else 0
        n_pos = int(sub_roc["n_pos"].iloc[0]) if len(sub_roc) > 0 else 0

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

        ax.set_title(f"{active_title}\n[n={n_tot}, positives={n_pos}]", fontweight="bold", fontsize=9.8)
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    fig.suptitle(
        "Figure 4: Detecting High-Dice Silent Volumetry Failures — Native Confidence vs Boundary & Variance Predictors",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Source CSVs: results/figure4_roc_source.csv & results/stats_failure_detection.csv (patient-cluster bootstrap CIs in table).",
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

    hyp_df = run_hypothesis_tests(dfs)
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
