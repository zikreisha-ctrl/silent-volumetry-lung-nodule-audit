"""Controlled segmentation training, checkpointing/resumability, and native-space inference CLI.

Supports:
  --smoke-test     Fast 16-nodule, 2-epoch end-to-end verification (strictly patient-disjoint)
  --arm            dice | dice_bce
  --arch           unet3d | unet25d (fallback)
  --resume         Resume cleanly from last_checkpoint.pt
  --cohort-csv     Path to cohort_manifest.csv
  --split-csv      Path to splits.csv
  --output-dir     Output directory for checkpoints, logs, and per-nodule predictions
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import (
    NodulePatchDataset,
    attach_coord_channels,
    normalize_hu,
    resample_native_to_working,
    resample_working_prob_to_native,
)
from src.data.splits import verify_zero_patient_leakage
from src.metrics.geometry import compute_physical_volume_mm3
from src.models.losses import build_loss
from src.models.unet25d import FallbackUNet25D
from src.models.unet3d import LightweightUNet3D
from src.utils.seeding import collect_environment_info, make_worker_init_fn, seed_everything


def build_model(arch: str, model_cfg: dict) -> nn.Module:
    base_ch = int(model_cfg["base_channels"])
    dropout_p = float(model_cfg["dropout_p"])
    init_bias = float(model_cfg.get("init_head_bias", -3.0))
    if arch == "unet3d":
        return LightweightUNet3D(
            in_channels=int(model_cfg["in_channels_3d"]),
            base_channels=base_ch,
            dropout_p=dropout_p,
            init_head_bias=init_bias,
        )
    if arch == "unet25d":
        return FallbackUNet25D(
            in_slices=int(model_cfg["in_slices_25d"]),
            base_channels=base_ch,
            dropout_p=dropout_p,
            init_head_bias=init_bias,
        )
    raise ValueError(f"Unsupported architecture '{arch}'. Expected 'unet3d' or 'unet25d'.")


def enable_mc_dropout(model: nn.Module) -> None:
    """Keep normalization layers in eval mode while enabling Dropout2d/Dropout3d for MC-Dropout."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


def compute_hard_dice_batch(logits: torch.Tensor, targets: torch.Tensor, thresh: float = 0.5) -> float:
    preds = (torch.sigmoid(logits) >= thresh).float()
    dims = tuple(range(1, preds.ndim))
    inter = torch.sum(preds * targets, dim=dims)
    denom = torch.sum(preds, dim=dims) + torch.sum(targets, dim=dims)
    dice = torch.where(denom > 0, (2.0 * inter) / denom, torch.ones_like(denom))
    return float(dice.mean().item())


def select_smoke_test_subset(merged_df: pd.DataFrame, total_nodules: int = 16) -> pd.DataFrame:
    """Select a deterministic, strictly patient-disjoint 16-nodule subset (10 train / 3 val / 3 test)."""
    quotas = {"train": 10, "val": 3, "test": 3}
    parts = []
    for split_name, q in quotas.items():
        sub = merged_df[merged_df["split"] == split_name].sort_values("nodule_id").head(q)
        parts.append(sub)
    smoke_df = pd.concat(parts, ignore_index=True)
    assert len(smoke_df) == min(total_nodules, len(merged_df))
    verify_zero_patient_leakage(smoke_df[["patient_id", "nodule_id", "split", "size_bin"]])
    return smoke_df


def run_inference_and_save(
    model: nn.Module,
    eval_df: pd.DataFrame,
    repo_root: Path,
    pred_dir: Path,
    device: torch.device,
    cfg: dict,
    seed: int,
) -> Dict[str, Any]:
    """Run deterministic inference, TTA flip ensemble, and MC-Dropout in native physical space."""
    pred_dir.mkdir(parents=True, exist_ok=True)
    target_shape = tuple(int(v) for v in cfg["patch"]["shape_zyx"])
    target_spacing = float(cfg["patch"]["working_spacing_mm"])
    hu_min = float(cfg["patch"]["hu_clip_min"])
    hu_max = float(cfg["patch"]["hu_clip_max"])
    use_coords = bool(cfg["patch"].get("use_coord_channels", True))
    prob_thresh = float(cfg["inference"]["prob_threshold"])
    tta_flips: List[List[int]] = cfg["inference"]["tta_flips"]
    mc_passes = int(cfg["inference"]["mc_dropout_passes"])

    dice_scores = []
    model.eval()

    for _, row in eval_df.iterrows():
        nodule_id = str(row["nodule_id"])
        crop_path = repo_root / str(row["crop_path"])
        npz = np.load(crop_path)
        image_hu = npz["image_hu"].astype(np.float32)
        mask_gt = npz["mask_gt"].astype(np.uint8)
        spacing_zyx = tuple(float(v) for v in npz["spacing_zyx_mm"])

        img_w, _ = resample_native_to_working(
            image_hu=image_hu,
            mask_gt=None,
            native_spacing_zyx=spacing_zyx,
            target_shape=target_shape,
            target_spacing_mm=target_spacing,
            shift_mm=(0.0, 0.0, 0.0),
            cval_hu=hu_min,
        )
        img_norm = normalize_hu(img_w, hu_min, hu_max)
        x_in = attach_coord_channels(img_norm, use_coords=use_coords)
        x_tensor = torch.from_numpy(x_in[None, ...]).to(device)  # (1, C, Z, Y, X)

        # 1. Deterministic native prediction
        model.eval()
        with torch.no_grad():
            prob_work = torch.sigmoid(model(x_tensor))[0, 0].cpu().numpy().astype(np.float32)
        prob_native = resample_working_prob_to_native(
            prob_work,
            native_shape=image_hu.shape,
            native_spacing_zyx=spacing_zyx,
            target_spacing_mm=target_spacing,
        )
        pred_mask_native = (prob_native >= prob_thresh).astype(np.uint8)

        # Native physical Dice check
        inter = int(np.count_nonzero((pred_mask_native > 0) & (mask_gt > 0)))
        denom = int(np.count_nonzero(pred_mask_native > 0)) + int(np.count_nonzero(mask_gt > 0))
        dice_val = (2.0 * inter / denom) if denom > 0 else 1.0
        dice_scores.append(dice_val)

        # 2. TTA flip ensemble (physical volumes in mm^3)
        tta_vols = []
        with torch.no_grad():
            for flip_axes in tta_flips:
                if flip_axes:
                    img_aug = np.flip(img_norm, axis=tuple(flip_axes)).copy()
                    x_aug = torch.from_numpy(attach_coord_channels(img_aug, use_coords=use_coords)[None, ...]).to(device)
                    p_aug = torch.sigmoid(model(x_aug))[0, 0].cpu().numpy().astype(np.float32)
                    p_unflip = np.flip(p_aug, axis=tuple(flip_axes)).copy()
                else:
                    p_unflip = prob_work
                p_nat = resample_working_prob_to_native(
                    p_unflip,
                    native_shape=image_hu.shape,
                    native_spacing_zyx=spacing_zyx,
                    target_spacing_mm=target_spacing,
                )
                tta_vols.append(compute_physical_volume_mm3(p_nat >= prob_thresh, spacing_zyx))

        # 3. MC-Dropout passes (physical volumes in mm^3)
        mc_vols = []
        if mc_passes > 0:
            # Seed deterministically per nodule so MC-Dropout is 100% reproducible
            nodule_seed = seed + (abs(hash(nodule_id)) % 100000)
            torch.manual_seed(nodule_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(nodule_seed)
            enable_mc_dropout(model)
            with torch.no_grad():
                for _ in range(mc_passes):
                    p_mc = torch.sigmoid(model(x_tensor))[0, 0].cpu().numpy().astype(np.float32)
                    p_mc_nat = resample_working_prob_to_native(
                        p_mc,
                        native_shape=image_hu.shape,
                        native_spacing_zyx=spacing_zyx,
                        target_spacing_mm=target_spacing,
                    )
                    mc_vols.append(compute_physical_volume_mm3(p_mc_nat >= prob_thresh, spacing_zyx))
            model.eval()

        np.savez_compressed(
            pred_dir / f"{nodule_id}.npz",
            prob_map_native=prob_native.astype(np.float16),
            pred_mask_native=pred_mask_native,
            tta_volumes_mm3=np.asarray(tta_vols, dtype=np.float64),
            mc_volumes_mm3=np.asarray(mc_vols, dtype=np.float64),
            spacing_zyx_mm=np.asarray(spacing_zyx, dtype=np.float64),
        )

    return {
        "n_evaluated": len(dice_scores),
        "mean_native_dice": float(np.mean(dice_scores)) if dice_scores else 0.0,
        "median_native_dice": float(np.median(dice_scores)) if dice_scores else 0.0,
        "count_dice_ge_090": int(sum(d >= 0.90 for d in dice_scores)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train controlled lung nodule segmentation model.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_config.yaml"))
    parser.add_argument("--arm", choices=["dice", "dice_bce"], required=True)
    parser.add_argument("--arch", choices=["unet3d", "unet25d"], default=None)
    parser.add_argument("--cohort-csv", type=Path, default=Path("results/cohort_manifest.csv"))
    parser.add_argument("--split-csv", type=Path, default=Path("results/splits.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--chunk-epochs", type=int, default=None, help="Run at most K epochs in this invocation before saving checkpoint and exiting cleanly.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--eval-splits", type=str, default=None, help="Comma-separated splits to predict, e.g. val,test")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    repo_root = args.config.resolve().parent.parent
    seed = int(args.seed if args.seed is not None else cfg["training"]["seed"])
    seed_everything(seed)

    arch = args.arch or str(cfg["model"]["primary_arch"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(
        args.batch_size
        if args.batch_size is not None
        else (cfg["training"]["batch_size_gpu"] if device.type == "cuda" else cfg["training"]["batch_size_cpu"])
    )
    epochs = int(
        args.epochs
        if args.epochs is not None
        else (cfg["training"]["smoke_test_epochs"] if args.smoke_test else cfg["training"]["epochs"])
    )

    cohort_df = pd.read_csv(args.cohort_csv)
    split_df = pd.read_csv(args.split_csv)
    verify_zero_patient_leakage(split_df)

    merged_df = cohort_df.merge(
        split_df[["nodule_id", "split"]],
        on="nodule_id",
        how="inner",
        validate="one_to_one",
    )
    assert len(merged_df) == len(cohort_df), "Mismatch between cohort_manifest.csv and splits.csv!"

    if args.smoke_test:
        merged_df = select_smoke_test_subset(merged_df, total_nodules=int(cfg["training"]["smoke_test_nodules"]))

    train_df = merged_df[merged_df["split"] == "train"].reset_index(drop=True)
    val_df = merged_df[merged_df["split"] == "val"].reset_index(drop=True)
    eval_split_list = (
        [s.strip() for s in args.eval_splits.split(",") if s.strip()]
        if args.eval_splits
        else list(cfg["inference"]["eval_splits"])
    )
    eval_df = merged_df[merged_df["split"].isin(eval_split_list)].reset_index(drop=True)

    # Double-check zero patient overlap between train and val/eval
    train_patients = set(train_df["patient_id"].astype(str))
    eval_patients = set(eval_df["patient_id"].astype(str))
    if "train" not in eval_split_list:
        assert train_patients.isdisjoint(eval_patients), "PATIENT LEAKAGE between train and eval splits!"

    run_subdir = f"{args.arm}_{arch}_smoke" if args.smoke_test else f"{args.arm}_{arch}"
    arm_dir = args.output_dir / run_subdir
    arm_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = arm_dir / "last_checkpoint.pt"
    best_ckpt_path = arm_dir / "best_checkpoint.pt"
    log_csv_path = arm_dir / "training_log.csv"
    pred_dir = arm_dir / "predictions"

    target_shape = tuple(int(v) for v in cfg["patch"]["shape_zyx"])
    target_spacing = float(cfg["patch"]["working_spacing_mm"])
    hu_min = float(cfg["patch"]["hu_clip_min"])
    hu_max = float(cfg["patch"]["hu_clip_max"])
    use_coords = bool(cfg["patch"].get("use_coord_channels", True))

    train_ds = NodulePatchDataset(
        train_df,
        repo_root=repo_root,
        target_shape=target_shape,
        target_spacing_mm=target_spacing,
        hu_min=hu_min,
        hu_max=hu_max,
        augment=True,
        random_shift_mm=float(cfg["augmentation"]["random_shift_mm"]),
        hu_shift_std=float(cfg["augmentation"]["hu_shift_std"]),
        hu_noise_std=float(cfg["augmentation"]["hu_noise_std"]),
        use_coord_channels=use_coords,
    )
    val_ds = NodulePatchDataset(
        val_df,
        repo_root=repo_root,
        target_shape=target_shape,
        target_spacing_mm=target_spacing,
        hu_min=hu_min,
        hu_max=hu_max,
        augment=False,
        use_coord_channels=use_coords,
    )

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(cfg["training"]["num_workers"]),
        worker_init_fn=make_worker_init_fn(seed),
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(cfg["training"]["num_workers"]),
    )

    model = build_model(arch, cfg["model"]).to(device)
    criterion = build_loss(args.arm, cfg["losses"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    start_epoch = 1
    best_val_dice = -1.0
    history: List[Dict[str, Any]] = []

    if args.resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_dice = float(ckpt["best_val_dice"])
        history = list(ckpt.get("history", []))
        print(f"[RESUME] Loaded {last_ckpt_path} at epoch {start_epoch - 1} (best_val_dice={best_val_dice:.4f})")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    end_epoch = epochs
    if args.chunk_epochs is not None:
        end_epoch = min(epochs, start_epoch + int(args.chunk_epochs) - 1)

    if not args.predict_only:
        for epoch in range(start_epoch, end_epoch + 1):
            ep_start = time.time()
            model.train()
            train_losses = []
            train_dices = []
            for batch in train_loader:
                imgs = batch["image"].to(device)
                masks = batch["mask"].to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(imgs)
                loss = criterion(logits, masks)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["grad_clip_norm"]))
                optimizer.step()
                train_losses.append(float(loss.item()))
                train_dices.append(compute_hard_dice_batch(logits.detach(), masks))

            scheduler.step()

            model.eval()
            val_losses = []
            val_dices = []
            with torch.no_grad():
                for batch in val_loader:
                    imgs = batch["image"].to(device)
                    masks = batch["mask"].to(device)
                    logits = model(imgs)
                    loss = criterion(logits, masks)
                    val_losses.append(float(loss.item()))
                    val_dices.append(compute_hard_dice_batch(logits, masks))

            mean_tr_loss = float(np.mean(train_losses))
            mean_tr_dice = float(np.mean(train_dices))
            mean_val_loss = float(np.mean(val_losses))
            mean_val_dice = float(np.mean(val_dices))
            ep_sec = time.time() - ep_start

            row_log = {
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": round(mean_tr_loss, 6),
                "train_dice": round(mean_tr_dice, 6),
                "val_loss": round(mean_val_loss, 6),
                "val_dice": round(mean_val_dice, 6),
                "epoch_sec": round(ep_sec, 2),
            }
            history.append(row_log)

            # Write log CSV atomically after every epoch (Colab interruption-safe)
            with open(log_csv_path, "w", newline="", encoding="utf-8") as lf:
                writer = csv.DictWriter(lf, fieldnames=list(row_log.keys()))
                writer.writeheader()
                writer.writerows(history)

            state = {
                "epoch": epoch,
                "arm": args.arm,
                "arch": arch,
                "seed": seed,
                "best_val_dice": max(best_val_dice, mean_val_dice),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "history": history,
                "config": cfg,
            }
            torch.save(state, last_ckpt_path)

            if mean_val_dice >= best_val_dice:
                best_val_dice = mean_val_dice
                state["best_val_dice"] = best_val_dice
                torch.save(state, best_ckpt_path)

            print(
                f"[{args.arm}|{arch}] Epoch {epoch:03d}/{epochs:03d} | "
                f"tr_loss={mean_tr_loss:.4f} tr_dice={mean_tr_dice:.4f} | "
                f"val_loss={mean_val_loss:.4f} val_dice={mean_val_dice:.4f} | {ep_sec:.1f}s"
            )

    if not args.predict_only and end_epoch < epochs:
        print(f"[CHUNK DONE] Completed through epoch {end_epoch}/{epochs}; re-run with --resume to continue.")
        return

    # Load best checkpoint for native-space inference & prediction export
    eval_ckpt = best_ckpt_path if best_ckpt_path.exists() else last_ckpt_path
    ckpt = torch.load(eval_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    inf_summary = run_inference_and_save(
        model=model,
        eval_df=eval_df,
        repo_root=repo_root,
        pred_dir=pred_dir,
        device=device,
        cfg=cfg,
        seed=seed,
    )

    total_sec = time.time() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    )
    peak_ram_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    n_params = int(sum(p.numel() for p in model.parameters()))

    meta = {
        "arm": args.arm,
        "arch": arch,
        "smoke_test": bool(args.smoke_test),
        "seed": seed,
        "epochs_completed": int(ckpt["epoch"]),
        "best_val_dice": round(float(ckpt["best_val_dice"]), 6),
        "n_params": n_params,
        "n_train_nodules": int(len(train_df)),
        "n_val_nodules": int(len(val_df)),
        "n_eval_nodules": int(len(eval_df)),
        "eval_splits": eval_split_list,
        "patient_leakage_verified_zero": True,
        "device": str(device),
        "peak_vram_mb": peak_vram_mb,
        "peak_rss_ram_mb": peak_ram_mb,
        "wall_time_sec": round(total_sec, 2),
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "training_log_csv": str(log_csv_path),
        "predictions_dir": str(pred_dir),
        "inference_summary": inf_summary,
        "environment": collect_environment_info(seed),
    }
    with open(arm_dir / "run_metadata.json", "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
