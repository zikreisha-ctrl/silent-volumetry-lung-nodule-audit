"""Patient-level stratified train/val/test split generator with strict anti-leakage checks."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

from src.utils.seeding import seed_everything


def verify_zero_patient_leakage(split_df: pd.DataFrame) -> None:
    """Raise AssertionError if any patient_id appears in more than one split."""
    required = {"patient_id", "nodule_id", "split", "size_bin"}
    missing = required - set(split_df.columns)
    if missing:
        raise AssertionError(f"Split CSV missing required columns: {missing}")

    if not split_df["nodule_id"].is_unique:
        raise AssertionError("Duplicate nodule_id rows found in split CSV.")

    split_patients: Dict[str, set] = {}
    for split_name, grp in split_df.groupby("split"):
        split_patients[str(split_name)] = set(grp["patient_id"].astype(str).unique())

    names = sorted(split_patients.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_patients[names[i]] & split_patients[names[j]]
            if overlap:
                raise AssertionError(
                    f"PATIENT LEAKAGE DETECTED between '{names[i]}' and '{names[j]}': {sorted(overlap)[:5]}"
                )


def generate_patient_splits(
    manifest_df: pd.DataFrame,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
    test_frac: float = 0.20,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign each unique patient deterministically to train/val/test, stratified by size bin."""
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.0")

    seed_everything(seed)
    rng = np.random.default_rng(seed)

    # Determine global size-bin rarity order so patients carrying rare bins are stratified first
    bin_counts = manifest_df["size_bin"].value_counts().to_dict()
    rarity_order = sorted(bin_counts.keys(), key=lambda b: (bin_counts[b], b))
    rarity_rank = {b: idx for idx, b in enumerate(rarity_order)}

    # Assign each patient a stratification stratum = their rarest nodule size bin
    patient_strata: Dict[str, str] = {}
    for pid, grp in manifest_df.groupby("patient_id"):
        bins = list(grp["size_bin"].unique())
        bins.sort(key=lambda b: rarity_rank[b])
        patient_strata[str(pid)] = bins[0]

    stratum_to_patients: Dict[str, List[str]] = {}
    for pid, strat in sorted(patient_strata.items()):
        stratum_to_patients.setdefault(strat, []).append(pid)

    patient_to_split: Dict[str, str] = {}
    for strat in sorted(stratum_to_patients.keys()):
        pids = list(stratum_to_patients[strat])
        rng.shuffle(pids)
        n = len(pids)
        n_test = max(1, int(round(n * test_frac))) if n >= 3 else (1 if n >= 2 else 0)
        n_val = max(1, int(round(n * val_frac))) if n >= 5 else (1 if n >= 3 else 0)
        n_train = n - n_test - n_val
        if n_train < 1:
            n_train = max(1, n - n_test)
            n_val = n - n_train - n_test

        for pid in pids[:n_train]:
            patient_to_split[pid] = "train"
        for pid in pids[n_train : n_train + n_val]:
            patient_to_split[pid] = "val"
        for pid in pids[n_train + n_val :]:
            patient_to_split[pid] = "test"

    split_df = manifest_df[["patient_id", "nodule_id", "size_bin"]].copy()
    split_df["split"] = split_df["patient_id"].astype(str).map(patient_to_split)
    split_df = split_df[["patient_id", "nodule_id", "split", "size_bin"]].reset_index(drop=True)

    verify_zero_patient_leakage(split_df)
    return split_df


def verify_zero_fold_leakage(folds_df: pd.DataFrame) -> None:
    """Assert strict patient-level zero leakage across rotating k-fold CV splits.

    Enforces:
      1. Required columns: fold, patient_id, nodule_id, split, size_bin.
      2. Within every fold: zero patient overlap across train/val/test and unique nodule_id.
      3. Across all folds: every unique patient_id and every unique nodule_id appears in
         split == 'test' in EXACTLY 1 fold (strictly out-of-fold evaluation).
    """
    required = {"fold", "patient_id", "nodule_id", "split", "size_bin"}
    missing = required - set(folds_df.columns)
    if missing:
        raise AssertionError(f"CV folds table missing required columns: {missing}")

    folds = sorted(folds_df["fold"].unique().tolist())
    if len(folds) < 2:
        raise AssertionError(f"Expected at least 2 CV folds, got {len(folds)}.")

    all_patients = set(folds_df["patient_id"].astype(str).unique())
    all_nodules = set(folds_df["nodule_id"].astype(str).unique())

    test_patient_fold_counts: Dict[str, int] = {p: 0 for p in all_patients}
    test_nodule_fold_counts: Dict[str, int] = {n: 0 for n in all_nodules}

    for fold_id in folds:
        sub = folds_df[folds_df["fold"] == fold_id]
        if set(sub["nodule_id"].astype(str).unique()) != all_nodules:
            raise AssertionError(f"Fold {fold_id} does not cover the full cohort of nodules.")
        if set(sub["split"].astype(str).unique()) != {"train", "val", "test"}:
            raise AssertionError(
                f"Fold {fold_id} must contain train, val, and test splits; got {sorted(sub['split'].unique())}."
            )
        verify_zero_patient_leakage(sub[["patient_id", "nodule_id", "split", "size_bin"]])

        test_sub = sub[sub["split"] == "test"]
        for pid in test_sub["patient_id"].astype(str).unique():
            test_patient_fold_counts[pid] += 1
        for nid in test_sub["nodule_id"].astype(str).unique():
            test_nodule_fold_counts[nid] += 1

    bad_patients = {p: c for p, c in test_patient_fold_counts.items() if c != 1}
    if bad_patients:
        sample = sorted(bad_patients.items())[:5]
        raise AssertionError(
            f"FOLD LEAKAGE / COVERAGE ERROR: every patient_id must appear in 'test' in exactly 1 fold; bad={sample}"
        )

    bad_nodules = {n: c for n, c in test_nodule_fold_counts.items() if c != 1}
    if bad_nodules:
        sample = sorted(bad_nodules.items())[:5]
        raise AssertionError(
            f"FOLD LEAKAGE / COVERAGE ERROR: every nodule_id must appear in 'test' in exactly 1 fold; bad={sample}"
        )


def generate_patient_cv_folds(
    manifest_df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic patient-level stratified k-fold CV with rotating (k-2) train / 1 val / 1 test.

    For n_folds=5:
      - Fold f uses bucket f as strict out-of-fold 'test', bucket (f + 1) % 5 as inner 'val'
        (checkpoint selection only), and the remaining 3 buckets as 'train'.
      - Every patient (and every nodule) appears in 'test' in exactly 1 fold and in 'val' in exactly 1 fold.
    """
    if n_folds < 3:
        raise ValueError(f"Rotating train/val/test CV requires n_folds >= 3, got {n_folds}.")

    seed_everything(seed)
    rng = np.random.default_rng(seed)

    # Stratify patients by their rarest nodule size bin
    bin_counts = manifest_df["size_bin"].value_counts().to_dict()
    rarity_order = sorted(bin_counts.keys(), key=lambda b: (bin_counts[b], b))
    rarity_rank = {b: idx for idx, b in enumerate(rarity_order)}

    patient_strata: Dict[str, str] = {}
    for pid, grp in manifest_df.groupby("patient_id"):
        bins = list(grp["size_bin"].unique())
        bins.sort(key=lambda b: rarity_rank[b])
        patient_strata[str(pid)] = bins[0]

    stratum_to_patients: Dict[str, List[str]] = {}
    for pid, strat in sorted(patient_strata.items()):
        stratum_to_patients.setdefault(strat, []).append(pid)

    # Round-robin stratified assignment into n_folds patient buckets (balanced within +/-1 patient)
    patient_to_bucket: Dict[str, int] = {}
    cursor = 0
    for strat in sorted(stratum_to_patients.keys()):
        pids = list(stratum_to_patients[strat])
        rng.shuffle(pids)
        for pid in pids:
            patient_to_bucket[pid] = cursor % n_folds
            cursor += 1

    base = manifest_df[["patient_id", "nodule_id", "size_bin"]].copy()
    base["patient_id"] = base["patient_id"].astype(str)
    base["test_fold"] = base["patient_id"].map(patient_to_bucket).astype(int)

    fold_frames: List[pd.DataFrame] = []
    for fold_id in range(n_folds):
        val_bucket = (fold_id + 1) % n_folds
        fdf = base.copy()
        fdf["fold"] = int(fold_id)
        fdf["split"] = np.where(
            fdf["test_fold"] == fold_id,
            "test",
            np.where(fdf["test_fold"] == val_bucket, "val", "train"),
        )
        fold_frames.append(fdf[["fold", "patient_id", "nodule_id", "split", "size_bin", "test_fold"]])

    folds_df = pd.concat(fold_frames, ignore_index=True)
    verify_zero_fold_leakage(folds_df)
    return folds_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate patient-level stratified 5-fold CV and legacy train/val/test splits."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/cohort_config.yaml"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    repo_root = args.config.resolve().parent.parent
    manifest_csv = repo_root / cfg["paths"]["cohort_manifest_csv"]
    split_csv = repo_root / cfg["paths"]["split_csv"]
    cv_folds_csv = repo_root / cfg["paths"].get("cv_folds_csv", "results/cv_folds.csv")

    manifest_df = pd.read_csv(manifest_csv)
    seed = int(cfg["splits"]["seed"])
    n_folds = int(cfg["splits"].get("n_folds", 5))

    # 1. Primary 5-fold patient-level stratified CV (rotating 3 train / 1 val / 1 test)
    folds_df = generate_patient_cv_folds(manifest_df, n_folds=n_folds, seed=seed)
    folds_df.to_csv(cv_folds_csv, index=False)

    # 2. Legacy single split (kept deterministic for backwards-compatible single-split tests)
    split_df = generate_patient_splits(
        manifest_df,
        train_frac=float(cfg["splits"]["train_frac"]),
        val_frac=float(cfg["splits"]["val_frac"]),
        test_frac=float(cfg["splits"]["test_frac"]),
        seed=seed,
    )
    split_df.to_csv(split_csv, index=False)

    print(f"5-Fold Patient-Level Stratified CV saved to {cv_folds_csv}:")
    test_only = folds_df[folds_df["split"] == "test"]
    print("\nOut-of-fold TEST nodules per fold x size_bin:")
    print(pd.crosstab(test_only["fold"], test_only["size_bin"], margins=True))
    print("\nUnique patients in TEST per fold:")
    print(test_only.groupby("fold")["patient_id"].nunique())


if __name__ == "__main__":
    main()
