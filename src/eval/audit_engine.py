"""Phase 3 Unified Out-of-Fold Audit Engine.

Aggregates strictly out-of-fold `test` predictions across all 5 patient-level CV folds
(n = 289 nodules across 146 patients, zero val+test mixing) and exports:
  - `results/master_audit_dice.csv`
  - `results/master_audit_dice_bce.csv`
  - `results/calibration_curves_source.csv`
  - `results/phase3_audit_summary.json`
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

from src.data.splits import verify_zero_fold_leakage, verify_zero_patient_leakage
from src.metrics.audit_metrics import audit_single_nodule, compute_binary_ece
from src.metrics.geometry import compute_signed_distance_mm
from src.utils.seeding import get_hardware_provenance


REQUIRED_MASTER_COLUMNS = [
    "patient_id",
    "nodule_id",
    "fold",
    "split",
    "arm",
    "size_bin",
    "spacing_x_mm",
    "spacing_y_mm",
    "spacing_z_mm",
    "gt_volume_mm3",
    "pred_volume_mm3",
    "signed_volume_error_pct",
    "abs_volume_error_pct",
    "dice",
    "gt_equivalent_diameter_mm",
    "pred_equivalent_diameter_mm",
    "delta_diameter_mm",
    "dice_ge_090",
    "silent_fail_15",
    "silent_fail_25",
    "global_ece",
    "foreground_ece",
    "fp_pred_conf_peak",
    "fp_pred_conf_mean",
    "fn_pred_conf_peak",
    "fn_pred_conf_mean",
    "fp_vs_fn_pred_conf_peak_gap",
    "fp_vs_fn_pred_conf_mean_gap",
    "missed_lesion_peak_fg_prob",
    "boundary_distance_bin_0_1mm_ece",
    "boundary_distance_bin_1_2mm_ece",
    "boundary_distance_bin_2_5mm_ece",
    "boundary_distance_bin_gt5mm_ece",
    "size_bin_global_ece",
    "size_bin_foreground_ece",
    "native_mean_foreground_confidence",
    "boundary_shell_entropy",
    "surface_to_volume_ratio",
    "signed_boundary_shell_probability_asymmetry",
    "tta_volume_rel_var",
    "mc_dropout_volume_rel_var",
    "na_reason",
]


def _resolve_arm_eval_table(
    arm: str,
    arch: str,
    cohort_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    pred_root: Path,
    eval_cfg: Dict[str, Any],
    smoke_test: bool,
) -> Tuple[Path, pd.DataFrame]:
    arm_root = pred_root / (f"{arm}_{arch}_smoke" if smoke_test else f"{arm}_{arch}")
    if not arm_root.exists():
        raise FileNotFoundError(f"Arm prediction root not found: {arm_root}")

    if smoke_test and (arm_root / "smoke_folds.csv").exists():
        active_folds = pd.read_csv(arm_root / "smoke_folds.csv")
        verify_zero_patient_leakage(active_folds[["patient_id", "nodule_id", "split", "size_bin"]])
    else:
        active_folds = folds_df.copy()
        if "fold" in active_folds.columns and active_folds["fold"].nunique() >= 2:
            verify_zero_fold_leakage(active_folds)
        else:
            verify_zero_patient_leakage(active_folds[["patient_id", "nodule_id", "split", "size_bin"]])
            if "fold" not in active_folds.columns:
                active_folds["fold"] = 0

    eval_splits = set(eval_cfg["statistics"]["primary_eval_splits"])
    test_folds = active_folds[active_folds["split"].isin(eval_splits)].copy()
    if not test_folds["nodule_id"].is_unique:
        raise AssertionError(
            f"Non-unique out-of-fold evaluation rows detected for arm={arm}; each nodule must appear once."
        )

    merged = cohort_df.merge(
        test_folds[["fold", "nodule_id", "split"]],
        on="nodule_id",
        how="inner",
        validate="one_to_one",
    )
    if not smoke_test and active_folds["fold"].nunique() >= 2:
        assert len(merged) == len(cohort_df), (
            f"Expected all {len(cohort_df)} out-of-fold test nodules, got {len(merged)}."
        )
    return arm_root, merged.sort_values(["fold", "nodule_id"]).reset_index(drop=True)


def evaluate_arm(
    arm: str,
    arch: str,
    cohort_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    pred_root: Path,
    repo_root: Path,
    eval_cfg: Dict[str, Any],
    smoke_test: bool = False,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    arm_root, eval_df = _resolve_arm_eval_table(
        arm=arm,
        arch=arch,
        cohort_df=cohort_df,
        folds_df=folds_df,
        pred_root=pred_root,
        eval_cfg=eval_cfg,
        smoke_test=smoke_test,
    )

    n_bins = int(eval_cfg["audit"]["ece_n_bins"])
    fg_dil_mm = float(eval_cfg["audit"]["foreground_roi_dilation_mm"])

    rows: List[Dict[str, Any]] = []
    # Pooled buffers by size_bin for size_bin_global_ece, size_bin_foreground_ece, and calibration curves
    pooled_global_p: Dict[str, List[np.ndarray]] = defaultdict(list)
    pooled_global_y: Dict[str, List[np.ndarray]] = defaultdict(list)
    pooled_fg_p: Dict[str, List[np.ndarray]] = defaultdict(list)
    pooled_fg_y: Dict[str, List[np.ndarray]] = defaultdict(list)
    pooled_bdist_p: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)
    pooled_bdist_y: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)

    for _, mrow in eval_df.iterrows():
        nid = str(mrow["nodule_id"])
        fold_id = int(mrow["fold"])
        pred_file = arm_root / f"fold_{fold_id}" / "predictions" / f"{nid}.npz"
        if not pred_file.exists():
            # Fallback for flat legacy layout if fold_k subdir is absent
            legacy_file = arm_root / "predictions" / f"{nid}.npz"
            if legacy_file.exists():
                pred_file = legacy_file
            else:
                raise FileNotFoundError(f"Missing out-of-fold prediction file for {nid} (fold {fold_id}): {pred_file}")

        gt_npz = np.load(repo_root / str(mrow["crop_path"]))
        pred_npz = np.load(pred_file)

        if "fold" in pred_npz:
            saved_fold = int(pred_npz["fold"])
            if saved_fold != fold_id:
                raise AssertionError(
                    f"FOLD MISMATCH for {nid}: expected fold={fold_id}, prediction file recorded fold={saved_fold}"
                )

        gt_mask = gt_npz["mask_gt"].astype(np.uint8)
        spacing_zyx = tuple(float(v) for v in gt_npz["spacing_zyx_mm"])
        pred_spacing = tuple(float(v) for v in pred_npz["spacing_zyx_mm"])
        if not np.allclose(spacing_zyx, pred_spacing, atol=1e-5):
            raise ValueError(f"Spacing mismatch for {nid}: GT {spacing_zyx} vs Pred {pred_spacing}")

        prob_map = pred_npz["prob_map_native"].astype(np.float32)
        tta_vols = pred_npz["tta_volumes_mm3"] if "tta_volumes_mm3" in pred_npz else None
        mc_vols = pred_npz["mc_volumes_mm3"] if "mc_volumes_mm3" in pred_npz else None

        meta = {
            "patient_id": str(mrow["patient_id"]),
            "nodule_id": nid,
            "fold": fold_id,
            "split": str(mrow["split"]),
            "arm": arm,
            "size_bin": str(mrow["size_bin"]),
        }
        row, b_arrays = audit_single_nodule(
            prob_map_native=prob_map,
            gt_mask_native=gt_mask,
            spacing_zyx_mm=spacing_zyx,
            tta_volumes_mm3=tta_vols,
            mc_volumes_mm3=mc_vols,
            meta=meta,
            eval_cfg=eval_cfg,
        )
        rows.append(row)

        sbin = meta["size_bin"]
        pooled_global_p[sbin].append(prob_map.ravel().astype(np.float32))
        pooled_global_y[sbin].append((gt_mask > 0).ravel().astype(np.uint8))

        sdf_gt = compute_signed_distance_mm(gt_mask > 0, spacing_zyx)
        fg_roi = sdf_gt <= fg_dil_mm
        pooled_fg_p[sbin].append(prob_map[fg_roi].astype(np.float32))
        pooled_fg_y[sbin].append((gt_mask > 0)[fg_roi].astype(np.uint8))

        for bname, (bp, by) in b_arrays.items():
            if bp.size > 0:
                pooled_bdist_p[(sbin, bname)].append(bp)
                pooled_bdist_y[(sbin, bname)].append(by)

    df = pd.DataFrame(rows)

    # Populate size_bin_global_ece and size_bin_foreground_ece
    sbin_global_map: Dict[str, float] = {}
    sbin_fg_map: Dict[str, float] = {}
    for sbin in sorted(pooled_global_p.keys()):
        g_ece, _ = compute_binary_ece(
            np.concatenate(pooled_global_p[sbin]),
            np.concatenate(pooled_global_y[sbin]),
            n_bins=n_bins,
        )
        f_ece, _ = compute_binary_ece(
            np.concatenate(pooled_fg_p[sbin]),
            np.concatenate(pooled_fg_y[sbin]),
            n_bins=n_bins,
        )
        sbin_global_map[sbin] = round(g_ece, 6)
        sbin_fg_map[sbin] = round(f_ece, 6)

    df["size_bin_global_ece"] = df["size_bin"].map(sbin_global_map)
    df["size_bin_foreground_ece"] = df["size_bin"].map(sbin_fg_map)

    # Build Figure 3 calibration curve source rows (strictly from real OOF predictions)
    calib_rows: List[Dict[str, Any]] = []
    for (sbin, bname), p_list in sorted(pooled_bdist_p.items()):
        p_all = np.concatenate(p_list)
        y_all = np.concatenate(pooled_bdist_y[(sbin, bname)])
        bin_ece, bin_recs = compute_binary_ece(p_all, y_all, n_bins=10)
        n_nodules_in_sbin = int((df["size_bin"] == sbin).sum())
        for rec in bin_recs:
            calib_rows.append(
                {
                    "arm": arm,
                    "size_bin": sbin,
                    "boundary_distance_bin": bname,
                    "n_nodules": n_nodules_in_sbin,
                    "pooled_ece": round(bin_ece, 6),
                    "prob_bin_idx": rec["bin_idx"],
                    "prob_bin_low": rec["bin_low"],
                    "prob_bin_high": rec["bin_high"],
                    "voxel_count": rec["count"],
                    "mean_pred_prob": round(rec["mean_prob"], 6),
                    "empirical_pos_rate": round(rec["empirical_pos_rate"], 6),
                }
            )

    # Validate required columns and zero undocumented NaNs
    for col in REQUIRED_MASTER_COLUMNS:
        assert col in df.columns, f"Missing required master audit column: {col}"

    strict_non_null = [
        "patient_id",
        "nodule_id",
        "fold",
        "split",
        "arm",
        "size_bin",
        "spacing_x_mm",
        "spacing_y_mm",
        "spacing_z_mm",
        "gt_volume_mm3",
        "pred_volume_mm3",
        "signed_volume_error_pct",
        "abs_volume_error_pct",
        "dice",
        "gt_equivalent_diameter_mm",
        "pred_equivalent_diameter_mm",
        "delta_diameter_mm",
        "dice_ge_090",
        "silent_fail_15",
        "silent_fail_25",
        "global_ece",
        "foreground_ece",
        "size_bin_global_ece",
        "size_bin_foreground_ece",
        "boundary_shell_entropy",
        "tta_volume_rel_var",
        "mc_dropout_volume_rel_var",
        "na_reason",
    ]
    for col in strict_non_null:
        n_na = int(df[col].isna().sum())
        if n_na > 0:
            raise AssertionError(f"Unexpected NaN in strict column '{col}' for arm={arm}: {n_na} rows")

    # Any NaN in conditional columns MUST have an explicit na_reason
    for _, r in df.iterrows():
        has_any_na = r.isna().any()
        if has_any_na and str(r["na_reason"]) == "none":
            na_cols = [c for c in df.columns if pd.isna(r[c])]
            raise AssertionError(f"Undocumented NaN in row {r['nodule_id']} columns {na_cols}")

    return df, calib_rows


def _collect_training_hardware_provenance(
    pred_root: Path,
    arm: str,
    arch: str,
    smoke_test: bool,
) -> List[str]:
    """Read deduplicated GPU/CPU device names logged in fold run_metadata.json files if present."""
    arm_root = pred_root / (f"{arm}_{arch}_smoke" if smoke_test else f"{arm}_{arch}")
    if not arm_root.exists():
        return []
    devices: List[str] = []
    meta_paths = sorted(arm_root.glob("fold_*/run_metadata.json"))
    legacy_meta = arm_root / "run_metadata.json"
    if legacy_meta.exists():
        meta_paths.append(legacy_meta)
    for mp in meta_paths:
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        dev = (
            meta.get("device_name")
            or (meta.get("hardware") or {}).get("device_name")
            or ((meta.get("environment") or {}).get("hardware") or {}).get("device_name")
        )
        if dev and str(dev) not in devices:
            devices.append(str(dev))
    return devices


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Unified Out-of-Fold Audit Engine across both loss arms.")
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval_config.yaml"))
    parser.add_argument("--cohort-csv", type=Path, default=Path("results/cohort_manifest.csv"))
    parser.add_argument("--folds-csv", type=Path, default=Path("results/cv_folds.csv"))
    parser.add_argument("--split-csv", type=Path, default=None, help="Optional legacy alias for --folds-csv.")
    parser.add_argument("--pred-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--arch", choices=["unet3d", "unet25d"], default="unet3d")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    with open(args.eval_config, "r", encoding="utf-8") as f:
        eval_cfg = yaml.safe_load(f)

    repo_root = args.eval_config.resolve().parent.parent
    cohort_df = pd.read_csv(args.cohort_csv)
    folds_path = args.split_csv if args.split_csv is not None else args.folds_csv
    folds_df = pd.read_csv(folds_path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_calib_rows: List[Dict[str, Any]] = []
    hardware_info = get_hardware_provenance()
    summary: Dict[str, Any] = {
        "device_name": hardware_info["device_name"],
        "hardware": hardware_info,
        "training_hardware": {},
    }

    for arm in ["dice", "dice_bce"]:
        df_arm, calib_rows = evaluate_arm(
            arm=arm,
            arch=args.arch,
            cohort_df=cohort_df,
            folds_df=folds_df,
            pred_root=args.pred_root,
            repo_root=repo_root,
            eval_cfg=eval_cfg,
            smoke_test=bool(args.smoke_test),
        )
        out_csv = args.output_dir / f"master_audit_{arm}.csv"
        df_arm.to_csv(out_csv, index=False)
        all_calib_rows.extend(calib_rows)

        n_rows = int(len(df_arm))
        n_ge90 = int(df_arm["dice_ge_090"].sum())
        n_sf15 = int(df_arm["silent_fail_15"].sum())
        n_sf25 = int(df_arm["silent_fail_25"].sum())
        n_missed = int(df_arm["missed_lesion_peak_fg_prob"].notna().sum())
        documented_na_rows = int((df_arm["na_reason"] != "none").sum())
        fp_mean_v = float(df_arm["fp_pred_conf_peak"].mean(skipna=True))
        fn_mean_v = float(df_arm["fn_pred_conf_peak"].mean(skipna=True))

        summary["training_hardware"][arm] = _collect_training_hardware_provenance(
            pred_root=args.pred_root,
            arm=arm,
            arch=args.arch,
            smoke_test=bool(args.smoke_test),
        )

        summary[arm] = {
            "csv_path": str(out_csv),
            "n_rows": n_rows,
            "n_folds_evaluated": int(df_arm["fold"].nunique()),
            "n_unique_patients": int(df_arm["patient_id"].nunique()),
            "mean_dice": round(float(df_arm["dice"].mean()), 4),
            "median_dice": round(float(df_arm["dice"].median()), 4),
            "n_dice_ge_090": n_ge90,
            "n_silent_fail_15": n_sf15,
            "silent_fail_15_rate_among_ge90": round(n_sf15 / n_ge90, 4) if n_ge90 > 0 else None,
            "n_silent_fail_25": n_sf25,
            "silent_fail_25_rate_among_ge90": round(n_sf25 / n_ge90, 4) if n_ge90 > 0 else None,
            "mean_global_ece": round(float(df_arm["global_ece"].mean()), 5),
            "mean_foreground_ece": round(float(df_arm["foreground_ece"].mean()), 5),
            "mean_fp_pred_conf_peak": round(fp_mean_v, 4) if np.isfinite(fp_mean_v) else None,
            "mean_fn_pred_conf_peak": round(fn_mean_v, 4) if np.isfinite(fn_mean_v) else None,
            "n_missed_lesions_dice_lt_010": n_missed,
            "documented_na_rows": documented_na_rows,
        }

    calib_df = pd.DataFrame(all_calib_rows)
    calib_csv = args.output_dir / "calibration_curves_source.csv"
    calib_df.to_csv(calib_csv, index=False)
    summary["calibration_curves_source_csv"] = str(calib_csv)

    with open(args.output_dir / "phase3_audit_summary.json", "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
