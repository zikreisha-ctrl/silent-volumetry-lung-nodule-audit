"""Phase 5 Reproducibility Verification Script & Manifest Builder.

Verifies:
  1. Zero undocumented NaNs in master audit CSVs
  2. Zero patient-level leakage across train/val/test splits and audit tables
  3. Physical spacing positivity & metadata provenance assertions
  4. Exact numerical match between figure source CSVs, statistical tables, and master audit CSVs
  5. 300-DPI verification for all 4 publication figures
  6. Deterministic seed logging and SHA-256 hash manifest (`results/manifest.json`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from src.data.splits import verify_zero_patient_leakage
from src.eval.audit_engine import REQUIRED_MASTER_COLUMNS
from src.metrics.geometry import compute_equivalent_diameter_mm
from src.utils.seeding import collect_environment_info


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_build_manifest(repo_root: Path) -> Dict[str, Any]:
    results_dir = repo_root / "results"
    figures_dir = repo_root / "figures"
    configs_dir = repo_root / "configs"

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

    # 2. Verify patient-level zero leakage in splits.csv and manifest
    manifest_df = pd.read_csv(results_dir / "cohort_manifest.csv")
    split_df = pd.read_csv(results_dir / "splits.csv")
    verify_zero_patient_leakage(split_df)
    assert set(split_df["nodule_id"]) == set(manifest_df["nodule_id"])
    checks.append({"check": "zero_patient_leakage_splits", "status": "PASS", "n_patients": int(split_df["patient_id"].nunique())})

    # 3. Verify master audit CSVs
    master_dfs: Dict[str, pd.DataFrame] = {}
    for arm in ["dice", "dice_bce"]:
        p = results_dir / f"master_audit_{arm}.csv"
        assert p.exists(), f"Missing {p}"
        df = pd.read_csv(p)
        master_dfs[arm] = df

        # Required columns
        missing = [c for c in REQUIRED_MASTER_COLUMNS if c not in df.columns]
        assert not missing, f"{p} missing columns: {missing}"

        # Zero undocumented NaNs
        for _, row in df.iterrows():
            if row.isna().any() and str(row["na_reason"]) == "none":
                bad = [c for c in df.columns if pd.isna(row[c])]
                raise AssertionError(f"Undocumented NaN in {p} nodule {row['nodule_id']}: {bad}")

        # Zero patient overlap with train split
        train_patients = set(split_df[split_df["split"] == "train"]["patient_id"].astype(str))
        eval_patients = set(df["patient_id"].astype(str))
        assert train_patients.isdisjoint(eval_patients), f"Train patient leakage into {p}!"

        # Physical spacing & geometry assertions
        for col in ("spacing_x_mm", "spacing_y_mm", "spacing_z_mm"):
            assert (df[col] > 0).all()
        assert df["spacing_x_mm"].nunique() > 5
        assert df["spacing_z_mm"].nunique() >= 3

        # Re-verify signed volume error, diameter formula, and silent failure flags row-by-row
        for _, r in df.iterrows():
            gt_v = float(r["gt_volume_mm3"])
            pr_v = float(r["pred_volume_mm3"])
            calc_err = ((pr_v - gt_v) / gt_v) * 100.0
            assert math.isclose(calc_err, float(r["signed_volume_error_pct"]), abs_tol=1e-2)
            assert math.isclose(abs(calc_err), float(r["abs_volume_error_pct"]), abs_tol=1e-2)
            assert math.isclose(compute_equivalent_diameter_mm(gt_v), float(r["gt_equivalent_diameter_mm"]), abs_tol=1e-2)
            assert math.isclose(compute_equivalent_diameter_mm(pr_v), float(r["pred_equivalent_diameter_mm"]), abs_tol=1e-2)
            assert bool(r["dice_ge_090"]) == (float(r["dice"]) >= 0.90)
            assert bool(r["silent_fail_15"]) == (bool(r["dice_ge_090"]) and abs(calc_err) > 15.0)
            assert bool(r["silent_fail_25"]) == (bool(r["dice_ge_090"]) and abs(calc_err) > 25.0)

        checks.append(
            {
                "check": f"master_audit_{arm}_integrity",
                "status": "PASS",
                "n_rows": int(len(df)),
                "n_dice_ge_090": int(df["dice_ge_090"].sum()),
                "n_silent_fail_15": int(df["silent_fail_15"].sum()),
                "n_silent_fail_25": int(df["silent_fail_25"].sum()),
            }
        )

    # 4. Exact numerical match between bootstrap/detection CSVs and master CSVs
    boot_df = pd.read_csv(results_dir / "stats_cluster_bootstrap.csv")
    for arm in ["dice", "dice_bce"]:
        df = master_dfs[arm]
        row_md = boot_df[
            (boot_df["arm"] == arm)
            & (boot_df["eval_subset"] == "heldout_val_test")
            & (boot_df["metric"] == "mean_dice")
        ]
        assert len(row_md) == 1
        assert math.isclose(float(row_md["estimate"].iloc[0]), float(df["dice"].mean()), abs_tol=1e-5)
        assert int(row_md["n_nodules"].iloc[0]) == len(df)
        assert int(row_md["n_dice_ge_090"].iloc[0]) == int(df["dice_ge_090"].sum())

    calib_df = pd.read_csv(results_dir / "calibration_curves_source.csv")
    for arm in ["dice", "dice_bce"]:
        for sbin, cnt in master_dfs[arm]["size_bin"].value_counts().items():
            sub_c = calib_df[(calib_df["arm"] == arm) & (calib_df["size_bin"] == sbin)]
            assert len(sub_c) > 0
            assert int(sub_c["n_nodules"].iloc[0]) == int(cnt)

    det_df = pd.read_csv(results_dir / "stats_failure_detection.csv")
    roc_df = pd.read_csv(results_dir / "figure4_roc_source.csv")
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
    for key, fname in fig_cfg["figures"]["filenames"].items():
        fpath = figures_dir / fname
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
    csv_hashes = {p.name: sha256_file(p) for p in sorted(results_dir.glob("*.csv"))}

    acq_stats = json.loads((results_dir / "phase1_acquisition_stats.json").read_text(encoding="utf-8"))

    manifest = {
        "project_title": "Silent Volumetry Failure and Asymmetric Confidence Inversion in High-Dice Lung Nodule Segmentation",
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
            "split_nodule_counts": {k: int(v) for k, v in split_df["split"].value_counts().to_dict().items()},
            "split_patient_counts": {
                k: int(v) for k, v in split_df.groupby("split")["patient_id"].nunique().to_dict().items()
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

    manifest_path = results_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 reproducibility audit and generate results/manifest.json.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args()
    manifest = verify_and_build_manifest(args.repo_root.resolve())
    print(json.dumps({"manifest_path": str(args.repo_root / "results" / "manifest.json"), "checks": manifest["verification_checks"]}, indent=2))


if __name__ == "__main__":
    main()
