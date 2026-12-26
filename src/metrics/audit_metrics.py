"""Unified physical-space audit metrics: Volumetry (#4), Calibration/Asymmetry (#1), and Bridge predictors."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import label as cc_label

from src.metrics.geometry import (
    compute_equivalent_diameter_mm,
    compute_physical_volume_mm3,
    compute_signed_distance_mm,
    compute_surface_to_volume_ratio,
    validate_physical_spacing,
)


def compute_binary_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Tuple[float, List[Dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) over equal-width bins in [0, 1].

    Returns (ece_scalar, per_bin_records). If probs is empty, returns (nan, []).
    """
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    n = p.size
    if n == 0:
        return float("nan"), []

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)

    ece = 0.0
    bin_records: List[Dict[str, Any]] = []
    for b in range(n_bins):
        mask_b = bin_idx == b
        cnt = int(np.count_nonzero(mask_b))
        if cnt == 0:
            continue
        mean_conf = float(np.mean(p[mask_b]))
        mean_acc = float(np.mean(y[mask_b]))
        ece += (cnt / n) * abs(mean_acc - mean_conf)
        bin_records.append(
            {
                "bin_idx": b,
                "bin_low": float(edges[b]),
                "bin_high": float(edges[b + 1]),
                "count": cnt,
                "mean_prob": mean_conf,
                "empirical_pos_rate": mean_acc,
            }
        )
    return float(ece), bin_records


def compute_binary_entropy(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Voxel-wise binary Shannon entropy in nats."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def compute_component_prob_stats(
    region_mask: np.ndarray,
    prob_map: np.ndarray,
    connectivity: int = 26,
) -> Tuple[float, float, float, int]:
    """Compute 3D connected-component peak and mean probabilities inside a binary error region.

    Returns:
      (max_component_peak_prob, mean_component_mean_prob, voxel_mean_prob, n_components)
    If region_mask is empty, returns (nan, nan, nan, 0).
    """
    reg = region_mask > 0
    if not np.any(reg):
        return float("nan"), float("nan"), float("nan"), 0

    structure = np.ones((3, 3, 3), dtype=np.int8) if connectivity == 26 else None
    labeled, n_comp = cc_label(reg, structure=structure)
    comp_peaks: List[float] = []
    comp_means: List[float] = []
    for cid in range(1, n_comp + 1):
        vals = prob_map[labeled == cid]
        comp_peaks.append(float(np.max(vals)))
        comp_means.append(float(np.mean(vals)))

    return (
        float(np.max(comp_peaks)),
        float(np.mean(comp_means)),
        float(np.mean(prob_map[reg])),
        int(n_comp),
    )


def audit_single_nodule(
    prob_map_native: np.ndarray,
    gt_mask_native: np.ndarray,
    spacing_zyx_mm: Tuple[float, float, float],
    tta_volumes_mm3: Optional[np.ndarray],
    mc_volumes_mm3: Optional[np.ndarray],
    meta: Dict[str, Any],
    eval_cfg: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Compute all Phase 3 audit metrics for a single nodule in native physical space.

    Returns:
      (row_dict, boundary_bin_arrays) where boundary_bin_arrays maps bin_name -> (probs_1d, gt_1d)
      for pooled size-bin calibration curve construction.
    """
    sz, sy, sx = validate_physical_spacing(spacing_zyx_mm)
    prob = np.clip(np.asarray(prob_map_native, dtype=np.float32), 0.0, 1.0)
    gt = (np.asarray(gt_mask_native) > 0)
    if prob.shape != gt.shape:
        raise ValueError(f"Shape mismatch: prob {prob.shape} vs gt {gt.shape}")

    thresh = float(eval_cfg["audit"]["prob_threshold"])
    n_bins = int(eval_cfg["audit"]["ece_n_bins"])
    fg_dil_mm = float(eval_cfg["audit"]["foreground_roi_dilation_mm"])
    shell_hw_mm = float(eval_cfg["audit"]["boundary_shell_halfwidth_mm"])
    conn = int(eval_cfg["audit"]["connectivity_3d"])
    dice_hi = float(eval_cfg["audit"]["dice_high_threshold"])
    missed_dice_thr = float(eval_cfg["audit"].get("missed_lesion_dice_threshold", 0.10))
    sf15_thr = float(eval_cfg["audit"]["silent_fail_pct_15"])
    sf25_thr = float(eval_cfg["audit"]["silent_fail_pct_25"])

    pred = prob >= thresh
    na_reasons: List[str] = []

    # 1. Volumetry (#4) in real physical units
    gt_vol = compute_physical_volume_mm3(gt, (sz, sy, sx))
    pred_vol = compute_physical_volume_mm3(pred, (sz, sy, sx))
    if gt_vol <= 0.0:
        raise ValueError(f"Ground truth volume is 0 for nodule {meta.get('nodule_id')}")

    signed_vol_err_pct = ((pred_vol - gt_vol) / gt_vol) * 100.0
    abs_vol_err_pct = abs(signed_vol_err_pct)

    tp = int(np.count_nonzero(pred & gt))
    fp_cnt = int(np.count_nonzero(pred & (~gt)))
    fn_cnt = int(np.count_nonzero((~pred) & gt))
    denom = 2 * tp + fp_cnt + fn_cnt
    dice = (2.0 * tp / denom) if denom > 0 else 1.0

    gt_diam = compute_equivalent_diameter_mm(gt_vol)
    pred_diam = compute_equivalent_diameter_mm(pred_vol)
    delta_diam = pred_diam - gt_diam

    dice_ge_090 = bool(dice >= dice_hi)
    silent_fail_15 = bool(dice_ge_090 and (abs_vol_err_pct > sf15_thr))
    silent_fail_25 = bool(dice_ge_090 and (abs_vol_err_pct > sf25_thr))

    # 2. Signed 3D Euclidean distance transform from GT boundary in physical mm
    sdf_gt = compute_signed_distance_mm(gt, (sz, sy, sx))
    abs_sdf_gt = np.abs(sdf_gt)

    # Global ECE vs Foreground-restricted ECE (5 mm physical dilation around GT: sdf_gt <= 5.0 mm)
    global_ece, _ = compute_binary_ece(prob, gt, n_bins=n_bins)
    fg_roi = sdf_gt <= fg_dil_mm
    foreground_ece, _ = compute_binary_ece(prob[fg_roi], gt[fg_roi], n_bins=n_bins)

    # Boundary-distance-stratified ECE (0-1, 1-2, 2-5, >5 mm)
    b_ece: Dict[str, float] = {}
    b_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for bdef in eval_cfg["audit"]["boundary_distance_bins_mm"]:
        bname = str(bdef["name"])
        lo = float(bdef["low"])
        hi = float(bdef["high"])
        if lo == 0.0:
            bmask = abs_sdf_gt <= hi
        else:
            bmask = (abs_sdf_gt > lo) & (abs_sdf_gt <= hi)
        if np.any(bmask):
            val_ece, _ = compute_binary_ece(prob[bmask], gt[bmask], n_bins=n_bins)
            b_ece[bname] = val_ece
            b_arrays[bname] = (prob[bmask].astype(np.float32), gt[bmask].astype(np.uint8))
        else:
            b_ece[bname] = float("nan")
            b_arrays[bname] = (np.array([], dtype=np.float32), np.array([], dtype=np.uint8))
            na_reasons.append(f"boundary_distance_bin_{bname}_ece:empty_bin")

    # 2a. Non-tautological Predicted-Class Error Confidence (#1) on [0.5, 1.0] for both error types:
    #   - FP: model wrongly predicted foreground (prob >= thresh outside GT) -> confidence = prob in [0.5, 1.0]
    #   - FN: model wrongly predicted background (prob < thresh inside GT)  -> confidence = 1.0 - prob in (0.5, 1.0]
    fp_mask = pred & (~gt)
    fn_mask = gt & (~pred)
    bg_conf = 1.0 - prob

    fp_pred_conf_peak, fp_pred_conf_mean, fp_pred_conf_vox_mean, fp_n_cc = compute_component_prob_stats(
        fp_mask, prob, connectivity=conn
    )
    fn_pred_conf_peak, fn_pred_conf_mean, fn_pred_conf_vox_mean, fn_n_cc = compute_component_prob_stats(
        fn_mask, bg_conf, connectivity=conn
    )

    if fp_n_cc == 0:
        na_reasons.append("fp_pred_conf:no_fp_voxels")
    if fn_n_cc == 0:
        na_reasons.append("fn_pred_conf:no_fn_voxels")

    fp_vs_fn_pred_conf_peak_gap = (
        float(fp_pred_conf_peak - fn_pred_conf_peak)
        if (math.isfinite(fp_pred_conf_peak) and math.isfinite(fn_pred_conf_peak))
        else float("nan")
    )
    fp_vs_fn_pred_conf_mean_gap = (
        float(fp_pred_conf_mean - fn_pred_conf_mean)
        if (math.isfinite(fp_pred_conf_mean) and math.isfinite(fn_pred_conf_mean))
        else float("nan")
    )
    if not math.isfinite(fp_vs_fn_pred_conf_peak_gap):
        na_reasons.append("fp_vs_fn_pred_conf_gap:missing_fp_or_fn")

    # 2b. Whole-lesion missed-nodule peak foreground probability (ONLY for dice < 0.10, untruncated max(prob[gt]))
    if dice < missed_dice_thr:
        missed_lesion_peak_fg_prob = float(np.max(prob[gt]))
    else:
        missed_lesion_peak_fg_prob = float("nan")
        na_reasons.append(f"missed_lesion_peak_fg_prob:dice_ge_{missed_dice_thr:.2f}")

    # 3. Bridge / failure-detection predictors
    if np.any(pred):
        native_mean_fg_conf = float(np.mean(prob[pred]))
        svr_pred = compute_surface_to_volume_ratio(pred, (sz, sy, sx))
    else:
        native_mean_fg_conf = float("nan")
        svr_pred = float("nan")
        na_reasons.append("native_mean_foreground_confidence:empty_pred_mask")
        na_reasons.append("surface_to_volume_ratio:empty_pred_mask")

    svr_gt = compute_surface_to_volume_ratio(gt, (sz, sy, sx))

    # Boundary-shell entropy within +/-2.0 mm physical shell around GT boundary (documented spec)
    gt_shell_mask = abs_sdf_gt <= shell_hw_mm
    if np.any(gt_shell_mask):
        boundary_shell_entropy = float(np.mean(compute_binary_entropy(prob[gt_shell_mask])))
    else:
        boundary_shell_entropy = float("nan")
        na_reasons.append("boundary_shell_entropy:empty_gt_shell")

    # Deployable GT-free boundary-shell predictors around predicted boundary (+/-2.0 mm)
    if np.any(pred) and not np.all(pred):
        sdf_pred = compute_signed_distance_mm(pred, (sz, sy, sx))
        abs_sdf_pred = np.abs(sdf_pred)
        pred_shell_mask = abs_sdf_pred <= shell_hw_mm
        pred_boundary_shell_entropy = (
            float(np.mean(compute_binary_entropy(prob[pred_shell_mask]))) if np.any(pred_shell_mask) else float("nan")
        )
        outer_shell = (sdf_pred > 0.0) & (sdf_pred <= shell_hw_mm)
        inner_shell = (sdf_pred < 0.0) & (sdf_pred >= -shell_hw_mm)
        if np.any(outer_shell) and np.any(inner_shell):
            p_out = float(np.mean(prob[outer_shell]))
            p_in_deficit = float(np.mean(1.0 - prob[inner_shell]))
            signed_asym_pred = p_out - p_in_deficit
        else:
            signed_asym_pred = float("nan")
            na_reasons.append("signed_boundary_shell_probability_asymmetry:empty_inner_or_outer_pred_shell")
    else:
        pred_boundary_shell_entropy = float("nan")
        signed_asym_pred = float("nan")
        na_reasons.append("pred_boundary_shell:degenerate_pred_mask")

    # TTA & MC-Dropout physical volume relative variance: scale-normalized squared CV (Var / Mean^2)
    # plus raw standard deviation in mm^3.
    if tta_volumes_mm3 is not None and len(tta_volumes_mm3) >= 2:
        tta_v = np.asarray(tta_volumes_mm3, dtype=np.float64)
        tta_mean = float(np.mean(tta_v))
        tta_std_mm3 = float(np.std(tta_v, ddof=1))
        tta_vol_rel_var = float(np.var(tta_v, ddof=1) / ((tta_mean**2) + 1e-8))
    else:
        tta_std_mm3 = float("nan")
        tta_vol_rel_var = float("nan")
        na_reasons.append("tta_volume_rel_var:insufficient_tta_passes")

    if mc_volumes_mm3 is not None and len(mc_volumes_mm3) >= 2:
        mc_v = np.asarray(mc_volumes_mm3, dtype=np.float64)
        mc_mean = float(np.mean(mc_v))
        mc_std_mm3 = float(np.std(mc_v, ddof=1))
        mc_vol_rel_var = float(np.var(mc_v, ddof=1) / ((mc_mean**2) + 1e-8))
    else:
        mc_std_mm3 = float("nan")
        mc_vol_rel_var = float("nan")
        na_reasons.append("mc_dropout_volume_rel_var:insufficient_mc_passes")

    row: Dict[str, Any] = {
        "patient_id": str(meta["patient_id"]),
        "nodule_id": str(meta["nodule_id"]),
        "fold": int(meta["fold"]) if ("fold" in meta and meta["fold"] is not None) else -1,
        "split": str(meta["split"]),
        "arm": str(meta["arm"]),
        "size_bin": str(meta["size_bin"]),
        "spacing_x_mm": round(sx, 6),
        "spacing_y_mm": round(sy, 6),
        "spacing_z_mm": round(sz, 6),
        "gt_volume_mm3": round(gt_vol, 4),
        "pred_volume_mm3": round(pred_vol, 4),
        "signed_volume_error_pct": round(signed_vol_err_pct, 4),
        "abs_volume_error_pct": round(abs_vol_err_pct, 4),
        "dice": round(dice, 6),
        "gt_equivalent_diameter_mm": round(gt_diam, 4),
        "pred_equivalent_diameter_mm": round(pred_diam, 4),
        "delta_diameter_mm": round(delta_diam, 4),
        "dice_ge_090": dice_ge_090,
        "silent_fail_15": silent_fail_15,
        "silent_fail_25": silent_fail_25,
        "global_ece": round(global_ece, 6),
        "foreground_ece": round(foreground_ece, 6),
        "fp_pred_conf_peak": round(fp_pred_conf_peak, 6) if math.isfinite(fp_pred_conf_peak) else float("nan"),
        "fp_pred_conf_mean": round(fp_pred_conf_mean, 6) if math.isfinite(fp_pred_conf_mean) else float("nan"),
        "fp_pred_conf_voxel_mean": (
            round(fp_pred_conf_vox_mean, 6) if math.isfinite(fp_pred_conf_vox_mean) else float("nan")
        ),
        "fp_n_components": fp_n_cc,
        "fn_pred_conf_peak": round(fn_pred_conf_peak, 6) if math.isfinite(fn_pred_conf_peak) else float("nan"),
        "fn_pred_conf_mean": round(fn_pred_conf_mean, 6) if math.isfinite(fn_pred_conf_mean) else float("nan"),
        "fn_pred_conf_voxel_mean": (
            round(fn_pred_conf_vox_mean, 6) if math.isfinite(fn_pred_conf_vox_mean) else float("nan")
        ),
        "fn_n_components": fn_n_cc,
        "fp_vs_fn_pred_conf_peak_gap": (
            round(fp_vs_fn_pred_conf_peak_gap, 6) if math.isfinite(fp_vs_fn_pred_conf_peak_gap) else float("nan")
        ),
        "fp_vs_fn_pred_conf_mean_gap": (
            round(fp_vs_fn_pred_conf_mean_gap, 6) if math.isfinite(fp_vs_fn_pred_conf_mean_gap) else float("nan")
        ),
        "missed_lesion_peak_fg_prob": (
            round(missed_lesion_peak_fg_prob, 6) if math.isfinite(missed_lesion_peak_fg_prob) else float("nan")
        ),
        "boundary_distance_bin_0_1mm_ece": round(b_ece["0_1mm"], 6) if math.isfinite(b_ece["0_1mm"]) else float("nan"),
        "boundary_distance_bin_1_2mm_ece": round(b_ece["1_2mm"], 6) if math.isfinite(b_ece["1_2mm"]) else float("nan"),
        "boundary_distance_bin_2_5mm_ece": round(b_ece["2_5mm"], 6) if math.isfinite(b_ece["2_5mm"]) else float("nan"),
        "boundary_distance_bin_gt5mm_ece": round(b_ece["gt5mm"], 6) if math.isfinite(b_ece["gt5mm"]) else float("nan"),
        # Populated at arm aggregation level in audit_engine.py:
        "size_bin_global_ece": float("nan"),
        "size_bin_foreground_ece": float("nan"),
        # Bridge / failure predictors:
        "native_mean_foreground_confidence": (
            round(native_mean_fg_conf, 6) if math.isfinite(native_mean_fg_conf) else float("nan")
        ),
        "boundary_shell_entropy": (
            round(boundary_shell_entropy, 6) if math.isfinite(boundary_shell_entropy) else float("nan")
        ),
        "pred_boundary_shell_entropy": (
            round(pred_boundary_shell_entropy, 6) if math.isfinite(pred_boundary_shell_entropy) else float("nan")
        ),
        "surface_to_volume_ratio": round(svr_pred, 6) if math.isfinite(svr_pred) else float("nan"),
        "gt_surface_to_volume_ratio": round(svr_gt, 6) if math.isfinite(svr_gt) else float("nan"),
        "signed_boundary_shell_probability_asymmetry": (
            round(signed_asym_pred, 6) if math.isfinite(signed_asym_pred) else float("nan")
        ),
        # Scale-normalized squared CV (Var / Mean^2) across TTA / MC-Dropout volume predictions:
        "tta_volume_rel_var": round(tta_vol_rel_var, 8) if math.isfinite(tta_vol_rel_var) else float("nan"),
        "tta_volume_std_mm3": round(tta_std_mm3, 4) if math.isfinite(tta_std_mm3) else float("nan"),
        "mc_dropout_volume_rel_var": round(mc_vol_rel_var, 8) if math.isfinite(mc_vol_rel_var) else float("nan"),
        "mc_dropout_volume_std_mm3": round(mc_std_mm3, 4) if math.isfinite(mc_std_mm3) else float("nan"),
        "na_reason": ";".join(na_reasons) if na_reasons else "none",
    }

    return row, b_arrays
