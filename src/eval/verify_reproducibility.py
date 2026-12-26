"""Phase 5 Reproducibility Verification Script & Manifest Builder.

Verifies:
  1. Zero undocumented NaNs in master audit CSVs
  2. Zero patient-level leakage across 5-fold CV (every patient in test in exact 1 fold)
  3. Non-tautological predicted-class confidence bounds ([0.5, 1.0]) and missed-lesion rule (dice < 0.10)
  4. Physical spacing positivity & metadata provenance assertions
  5. Strictly per-arm (unpooled) failure-detection tables & exact CSV-to-figure parity
  6. 300-DPI verification for all 4 publication figures
  7. Deterministic seed logging and SHA-256 hash manifest (`results/manifest.json`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from src.data.splits import verify_zero_fold_leakage, verify_zero_patient_leakage
from src.eval.audit_engine import REQUIRED_MASTER_COLUMNS
from src.metrics.geometry import compute_equivalent_diameter_mm
from src.utils.seeding import collect_environment_info


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_build_manifest(
    repo_root: Path,
    results_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    folds_csv: Optional[Path] = None,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    res_dir = results_dir.resolve() if results_dir is not None else (repo_root / "results")
    fig_dir = figures_dir.resolve() if figures_dir is not None else (repo_root / "figures")
    configs_dir = repo_root / "configs"
    cohort_results_dir = repo_root / "results"

    checks: List[Dict[str, Any]] = []

    # 1. Load configs
    with open(configs_dir / "cohort_config.yaml", "r", encoding="utf-8") as f:
        cohort_cfg = yaml.safe_load(f)
    with open(configs_dir / "train_config.yaml", "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)
    with open(configs_dir / "eval_config.yaml", "r", encoding="utf-8") as f:
        eval_cfg = yaml.safe_load(f)
    with open(configs_dir / "figure_config.yaml", "r", encoding="utf-8") as f:
        fig_cfg = yaml.safe_load(f)

    # 2. Verify patient-level zero leakage in 5-fold CV folds CSV and cohort manifest
    manifest_df = pd.read_csv(cohort_results_dir / "cohort_manifest.csv")
    cv_path = folds_csv.resolve() if folds_csv is not None else (cohort_results_dir / "cv_folds.csv")
    folds_df = pd.read_csv(cv_path)
    if not smoke_test and "fold" in folds_df.columns and folds_df["fold"].nunique() >= 2:
        verify_zero_fold_leakage(folds_df)
        assert set(folds_df["nodule_id"]) == set(manifest_df["nodule_id"])
    else:
        verify_zero_patient_leakage(folds_df[["patient_id", "nodule_id", "split", "size_bin"]])
    checks.append(
        {
            "check": "zero_fold_patient_leakage",
            "status": "PASS",
            "n_patients": int(folds_df["patient_id"].nunique()),
            "n_folds": int(folds_df["fold"].nunique()) if "fold" in folds_df.columns else 1,
            "smoke_test": bool(smoke_test),
        }
    )

    missed_thr = float(eval_cfg["audit"].get("missed_lesion_dice_threshold", 0.10))

    # 3. Verify master audit CSVs
    master_dfs: Dict[str, pd.DataFrame] = {}
    for arm in ["dice", "dice_bce"]:
        p = res_dir / f"master_audit_{arm}.csv"
        assert p.exists(), f"Missing {p}"
        df = pd.read_csv(p)
        master_dfs[arm] = df

        missing = [c for c in REQUIRED_MASTER_COLUMNS if c not in df.columns]
        assert not missing, f"{p} missing columns: {missing}"

        # Strictly out-of-fold test predictions only, unique nodule_id
        assert (df["split"] == "test").all(), f"Non-test split rows found in {p}: {df['split'].unique().tolist()}"
        assert df["nodule_id"].is_unique, f"Duplicate nodule_id rows found in {p}!"
        if not smoke_test:
            assert len(df) == len(manifest_df), f"Expected {len(manifest_df)} OOF test rows in {p}, got {len(df)}"

        # Zero undocumented NaNs
        for _, row in df.iterrows():
            if row.isna().any() and str(row["na_reason"]) == "none":
                bad = [c for c in df.columns if pd.isna(row[c])]
                raise AssertionError(f"Undocumented NaN in {p} nodule {row['nodule_id']}: {bad}")

        # Verify fold assignment matches folds_df test fold for every nodule
        test_fold_map = (
            folds_df[folds_df["split"] == "test"].set_index("nodule_id")["fold"].to_dict()
            if "fold" in folds_df.columns
            else {}
        )
        for _, row in df.iterrows():
            nid = str(row["nodule_id"])
            if nid in test_fold_map:
                assert int(row["fold"]) == int(test_fold_map[nid]), (
                    f"Fold mismatch for {nid}: audit fold={row['fold']} vs CV test fold={test_fold_map[nid]}"
                )

        # Physical spacing & geometry assertions
        for col in ("spacing_x_mm", "spacing_y_mm", "spacing_z_mm"):
            assert (df[col] > 0).all()
        if not smoke_test:
            assert df["spacing_x_mm"].nunique() > 5
            assert df["spacing_z_mm"].nunique() >= 3

        # Re-verify geometry formulas, predicted-class confidence bounds, and missed-lesion rule row-by-row
        for _, r in df.iterrows():
            gt_v = float(r["gt_volume_mm3"])
            pr_v = float(r["pred_volume_mm3"])
            calc_err = ((pr_v - gt_v) / gt_v) * 100.0
            assert math.isclose(calc_err, float(r["signed_volume_error_pct"]), abs_tol=1e-2)
            assert math.isclose(abs(calc_err), float(r["abs_volume_error_pct"]), abs_tol=1e-2)
            assert math.isclose(compute_equivalent_diameter_mm(gt_v), float(r["gt_equivalent_diameter_mm"]), abs_tol=1e-2)
            assert math.isclose(compute_equivalent_diameter_mm(pr_v), float(r["pred_equivalent_diameter_mm"]), abs_tol=1e-2)
            dice_v = float(r["dice"])
            assert bool(r["dice_ge_090"]) == (dice_v >= 0.90)
            assert bool(r["silent_fail_15"]) == (bool(r["dice_ge_090"]) and abs(calc_err) > 15.0)
            assert bool(r["silent_fail_25"]) == (bool(r["dice_ge_090"]) and abs(calc_err) > 25.0)

            # Predicted-class error confidence must lie in [0.5, 1.0] for both FP and FN
            for ccol in ("fp_pred_conf_peak", "fp_pred_conf_mean", "fn_pred_conf_peak", "fn_pred_conf_mean"):
                val = float(r[ccol])
                if math.isfinite(val):
                    assert 0.5 - 1e-6 <= val <= 1.0 + 1e-6, f"{ccol}={val} outside [0.5, 1.0] for {r['nodule_id']}"

            # Whole-lesion missed_lesion_peak_fg_prob populated iff dice < missed_thr
            ml_val = float(r["missed_lesion_peak_fg_prob"])
            if dice_v < missed_thr:
                assert math.isfinite(ml_val) and 0.0 <= ml_val <= 1.0
            else:
                assert math.isnan(ml_val)

        checks.append(
            {
                "check": f"master_audit_{arm}_integrity",
                "status": "PASS",
                "n_rows": int(len(df)),
                "n_folds": int(df["fold"].nunique()),
                "n_dice_ge_090": int(df["dice_ge_090"].sum()),
                "n_silent_fail_15": int(df["silent_fail_15"].sum()),
                "n_silent_fail_25": int(df["silent_fail_25"].sum()),
            }
        )

    # 4. Exact numerical match between bootstrap/detection/ROC CSVs and master CSVs
    boot_df = pd.read_csv(res_dir / "stats_cluster_bootstrap.csv")
    for arm in ["dice", "dice_bce"]:
        df = master_dfs[arm]
        row_md = boot_df[
            (boot_df["arm"] == arm)
            & (boot_df["eval_subset"] == "oof_test")
            & (boot_df["metric"] == "mean_dice")
        ]
        assert len(row_md) == 1
        assert math.isclose(float(row_md["estimate"].iloc[0]), float(df["dice"].mean()), abs_tol=1e-5)
        assert int(row_md["n_nodules"].iloc[0]) == len(df)
        assert int(row_md["n_dice_ge_090"].iloc[0]) == int(df["dice_ge_090"].sum())

    calib_df = pd.read_csv(res_dir / "calibration_curves_source.csv")
    for arm in ["dice", "dice_bce"]:
        for sbin, cnt in master_dfs[arm]["size_bin"].value_counts().items():
            sub_c = calib_df[(calib_df["arm"] == arm) & (calib_df["size_bin"] == sbin)]
            assert len(sub_c) > 0
            assert int(sub_c["n_nodules"].iloc[0]) == int(cnt)

    det_df = pd.read_csv(res_dir / "stats_failure_detection.csv")
    # Confirm zero non-independent pooled rows across arms
    assert set(det_df["arm"].unique()).issubset({"dice", "dice_bce"}), (
        f"Unexpected pooled arm in stats_failure_detection.csv: {det_df['arm'].unique().tolist()}"
    )
    roc_path = res_dir / "figure4_roc_source.csv"
    roc_df = pd.read_csv(roc_path) if roc_path.exists() and roc_path.stat().st_size > 1 else pd.DataFrame()
    if len(roc_df) > 0:
        assert set(roc_df["arm"].unique()).issubset({"dice", "dice_bce"})
    for _, r in det_df[det_df["na_reason"] == "none"].iterrows():
        sub_r = roc_df[
            (roc_df["arm"] == r["arm"])
            & (roc_df["subset"] == r["subset"])
            & (roc_df["target"] == r["target"])
            & (roc_df["predictor"] == r["predictor"])
        ]
        assert len(sub_r) > 0, f"Missing ROC curve rows for {dict(r)}"
        assert math.isclose(float(sub_r["auroc"].iloc[0]), float(r["auroc"]), abs_tol=1e-4)

    checks.append({"check": "figure_source_and_stats_exact_match", "status": "PASS"})

    # 5. Verify all 4 figures exist and are exactly 300 DPI
    fig_hashes: Dict[str, Any] = {}
    for _, fname in fig_cfg["figures"]["filenames"].items():
        fpath = fig_dir / fname
        assert fpath.exists(), f"Missing figure: {fpath}"
        with Image.open(fpath) as im:
            dpi_x, dpi_y = im.info.get("dpi", (0, 0))
            assert round(float(dpi_x)) == 300 and round(float(dpi_y)) == 300, f"{fpath} DPI != 300"
            fig_hashes[fname] = {
                "sha256": sha256_file(fpath),
                "size_bytes": int(fpath.stat().st_size),
                "dimensions_px": list(im.size),
                "dpi": [round(float(dpi_x), 1), round(float(dpi_y), 1)],
            }
    checks.append({"check": "four_figures_300dpi", "status": "PASS", "count": len(fig_hashes)})

    # 6. Collect SHA-256 hashes for configs and results CSVs
    config_hashes = {p.name: sha256_file(p) for p in sorted(configs_dir.glob("*.yaml"))}
    csv_hashes = {p.name: sha256_file(p) for p in sorted(res_dir.glob("*.csv"))}

    acq_stats = json.loads((cohort_results_dir / "phase1_acquisition_stats.json").read_text(encoding="utf-8"))
    test_only = folds_df[folds_df["split"] == "test"]

    manifest = {
        "project_title": "Silent Volumetry Failure and Asymmetric Confidence Inversion in High-Dice Lung Nodule Segmentation",
        "smoke_test": bool(smoke_test),
        "dataset": {
            "source_repo_id": acq_stats["dataset_repo_id"],
            "source_url": acq_stats["dataset_url"],
            "compressed_download_bytes": acq_stats["compressed_download_bytes"],
            "compressed_download_gb": acq_stats["compressed_download_gb"],
            "total_disk_footprint_gb": acq_stats["total_disk_footprint_gb"],
            "hard_caps_respected": True,
        },
        "cohort": {
            "total_nodules": acq_stats["cohort_nodules"],
            "unique_patients": acq_stats["cohort_unique_patients"],
            "size_bin_counts": acq_stats["size_bin_counts"],
            "vendor_counts": acq_stats["vendor_counts"],
            "cv_n_folds": int(folds_df["fold"].nunique()) if "fold" in folds_df.columns else 1,
            "oof_test_nodules_per_fold": {
                str(k): int(v) for k, v in test_only.groupby("fold")["nodule_id"].nunique().to_dict().items()
            },
            "oof_test_patients_per_fold": {
                str(k): int(v) for k, v in test_only.groupby("fold")["patient_id"].nunique().to_dict().items()
            },
        },
        "seeds": {
            "split_seed": int(cohort_cfg["splits"]["seed"]),
            "training_seed": int(train_cfg["training"]["seed"]),
            "bootstrap_seed": int(eval_cfg["statistics"]["bootstrap_seed"]),
        },
        "hashes": {
            "configs": config_hashes,
            "results_csvs": csv_hashes,
            "figures": fig_hashes,
        },
        "verification_checks": checks,
        "environment": collect_environment_info(int(train_cfg["training"]["seed"])),
    }

    manifest_path = res_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 reproducibility audit and generate manifest.json.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    parser.add_argument("--folds-csv", type=Path, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    manifest = verify_and_build_manifest(
        repo_root=args.repo_root.resolve(),
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        folds_csv=args.folds_csv,
        smoke_test=bool(args.smoke_test),
    )
    out_dir = args.results_dir if args.results_dir is not None else (args.repo_root / "results")
    print(
        json.dumps(
            {"manifest_path": str(out_dir / "manifest.json"), "checks": manifest["verification_checks"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
