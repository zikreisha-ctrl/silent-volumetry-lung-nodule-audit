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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate patient-level stratified train/val/test splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/cohort_config.yaml"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    repo_root = args.config.resolve().parent.parent
    manifest_csv = repo_root / cfg["paths"]["cohort_manifest_csv"]
    split_csv = repo_root / cfg["paths"]["split_csv"]

    manifest_df = pd.read_csv(manifest_csv)
    split_df = generate_patient_splits(
        manifest_df,
        train_frac=float(cfg["splits"]["train_frac"]),
        val_frac=float(cfg["splits"]["val_frac"]),
        test_frac=float(cfg["splits"]["test_frac"]),
        seed=int(cfg["splits"]["seed"]),
    )
    split_df.to_csv(split_csv, index=False)

    print("Patient-level split summary (nodules):")
    print(pd.crosstab(split_df["split"], split_df["size_bin"], margins=True))
    print("\nUnique patients per split:")
    print(split_df.groupby("split")["patient_id"].nunique())


if __name__ == "__main__":
    main()
