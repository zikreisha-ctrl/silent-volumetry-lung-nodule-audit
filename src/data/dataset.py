"""Physical-space resampling and PyTorch Dataset for 3D lung nodule segmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import map_coordinates
from torch.utils.data import Dataset


def normalize_hu(image_hu: np.ndarray, hu_min: float = -1000.0, hu_max: float = 400.0) -> np.ndarray:
    """Clip CT Hounsfield Units to lung/soft-tissue window and scale to [0, 1]."""
    clipped = np.clip(image_hu.astype(np.float32), hu_min, hu_max)
    return (clipped - hu_min) / (hu_max - hu_min)


def _working_grid_native_coords(
    native_shape: Tuple[int, int, int],
    native_spacing_zyx: Tuple[float, float, float],
    target_shape: Tuple[int, int, int],
    target_spacing_mm: float,
    shift_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute native-voxel floating coordinates corresponding to each working-grid voxel."""
    nz, ny, nx = native_shape
    sz, sy, sx = native_spacing_zyx
    tz, ty, tx = target_shape

    cz_nat = 0.5 * (nz - 1) + shift_mm[0] / sz
    cy_nat = 0.5 * (ny - 1) + shift_mm[1] / sy
    cx_nat = 0.5 * (nx - 1) + shift_mm[2] / sx

    z_offs = (np.arange(tz, dtype=np.float32) - 0.5 * (tz - 1)) * (target_spacing_mm / sz) + cz_nat
    y_offs = (np.arange(ty, dtype=np.float32) - 0.5 * (ty - 1)) * (target_spacing_mm / sy) + cy_nat
    x_offs = (np.arange(tx, dtype=np.float32) - 0.5 * (tx - 1)) * (target_spacing_mm / sx) + cx_nat
    return z_offs, y_offs, x_offs


def resample_native_to_working(
    image_hu: np.ndarray,
    mask_gt: Optional[np.ndarray],
    native_spacing_zyx: Tuple[float, float, float],
    target_shape: Tuple[int, int, int] = (48, 64, 64),
    target_spacing_mm: float = 0.75,
    shift_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    cval_hu: float = -1000.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Resample native physical 3D crop into isotropic working grid centered at crop physical center."""
    z_c, y_c, x_c = _working_grid_native_coords(
        image_hu.shape, native_spacing_zyx, target_shape, target_spacing_mm, shift_mm=shift_mm
    )
    zz, yy, xx = np.meshgrid(z_c, y_c, x_c, indexing="ij")
    coords = np.array([zz, yy, xx], dtype=np.float32)

    img_work = map_coordinates(
        image_hu.astype(np.float32),
        coords,
        order=1,
        mode="constant",
        cval=cval_hu,
    ).astype(np.float32)

    if mask_gt is None:
        return img_work, None

    mask_work = map_coordinates(
        mask_gt.astype(np.float32),
        coords,
        order=0,
        mode="constant",
        cval=0.0,
    )
    return img_work, (mask_work > 0.5).astype(np.float32)


def resample_working_prob_to_native(
    prob_work: np.ndarray,
    native_shape: Tuple[int, int, int],
    native_spacing_zyx: Tuple[float, float, float],
    target_spacing_mm: float = 0.75,
) -> np.ndarray:
    """Invert the physical coordinate map: resample predicted probability map back to native DICOM grid."""
    nz, ny, nx = native_shape
    sz, sy, sx = native_spacing_zyx
    tz, ty, tx = prob_work.shape

    cz_work = 0.5 * (tz - 1)
    cy_work = 0.5 * (ty - 1)
    cx_work = 0.5 * (tx - 1)

    z_nat_to_work = (np.arange(nz, dtype=np.float32) - 0.5 * (nz - 1)) * (sz / target_spacing_mm) + cz_work
    y_nat_to_work = (np.arange(ny, dtype=np.float32) - 0.5 * (ny - 1)) * (sy / target_spacing_mm) + cy_work
    x_nat_to_work = (np.arange(nx, dtype=np.float32) - 0.5 * (nx - 1)) * (sx / target_spacing_mm) + cx_work

    zz, yy, xx = np.meshgrid(z_nat_to_work, y_nat_to_work, x_nat_to_work, indexing="ij")
    coords = np.array([zz, yy, xx], dtype=np.float32)

    prob_nat = map_coordinates(
        prob_work.astype(np.float32),
        coords,
        order=1,
        mode="constant",
        cval=0.0,
    ).astype(np.float32)
    return np.clip(prob_nat, 0.0, 1.0)


def attach_coord_channels(img_norm: np.ndarray, use_coords: bool = True) -> np.ndarray:
    """Attach fixed [-1, 1] normalized 3D grid coordinate channels (no GT leakage)."""
    if not use_coords:
        return img_norm[None, ...].astype(np.float32)
    tz, ty, tx = img_norm.shape
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, tz, dtype=np.float32),
        np.linspace(-1.0, 1.0, ty, dtype=np.float32),
        np.linspace(-1.0, 1.0, tx, dtype=np.float32),
        indexing="ij",
    )
    return np.stack([img_norm.astype(np.float32), zz, yy, xx], axis=0)


class NodulePatchDataset(Dataset):
    """3D lung nodule dataset with exact physical-space resampling and optional augmentation."""

    def __init__(
        self,
        records: pd.DataFrame,
        repo_root: Path,
        target_shape: Tuple[int, int, int] = (48, 64, 64),
        target_spacing_mm: float = 0.75,
        hu_min: float = -1000.0,
        hu_max: float = 400.0,
        augment: bool = False,
        random_shift_mm: float = 3.0,
        random_flips: bool = True,
        random_rot90: bool = True,
        hu_shift_std: float = 0.03,
        hu_noise_std: float = 0.02,
        use_coord_channels: bool = True,
        cache_in_memory: bool = True,
    ) -> None:
        self.records = records.reset_index(drop=True)
        self.repo_root = Path(repo_root)
        self.target_shape = tuple(int(v) for v in target_shape)
        self.target_spacing_mm = float(target_spacing_mm)
        self.hu_min = float(hu_min)
        self.hu_max = float(hu_max)
        self.augment = augment
        self.random_shift_mm = float(random_shift_mm)
        self.random_flips = bool(random_flips)
        self.random_rot90 = bool(random_rot90)
        self.hu_shift_std = float(hu_shift_std)
        self.hu_noise_std = float(hu_noise_std)
        self.use_coord_channels = bool(use_coord_channels)
        self.cache_in_memory = cache_in_memory
        self._cache: Dict[int, Dict[str, Any]] = {}

        if self.cache_in_memory:
            for i in range(len(self.records)):
                self._load_native(i)

    def _load_native(self, idx: int) -> Dict[str, Any]:
        if idx in self._cache:
            return self._cache[idx]
        row = self.records.iloc[idx]
        crop_path = self.repo_root / str(row["crop_path"])
        npz = np.load(crop_path)
        item = {
            "image_hu": npz["image_hu"].astype(np.float32),
            "mask_gt": npz["mask_gt"].astype(np.uint8),
            "spacing_zyx_mm": tuple(float(v) for v in npz["spacing_zyx_mm"]),
            "nodule_id": str(row["nodule_id"]),
            "patient_id": str(row["patient_id"]),
            "split": str(row["split"]),
            "size_bin": str(row["size_bin"]),
        }
        if not self.augment:
            img_w, mask_w = resample_native_to_working(
                item["image_hu"],
                item["mask_gt"],
                item["spacing_zyx_mm"],
                target_shape=self.target_shape,
                target_spacing_mm=self.target_spacing_mm,
                shift_mm=(0.0, 0.0, 0.0),
                cval_hu=self.hu_min,
            )
            item["img_work_norm"] = normalize_hu(img_w, self.hu_min, self.hu_max)
            item["mask_work"] = mask_w
        if self.cache_in_memory:
            self._cache[idx] = item
        return item

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self._load_native(idx)
        if self.augment:
            shift = tuple(
                float(np.random.uniform(-self.random_shift_mm, self.random_shift_mm)) for _ in range(3)
            )
            img_w, mask_w = resample_native_to_working(
                item["image_hu"],
                item["mask_gt"],
                item["spacing_zyx_mm"],
                target_shape=self.target_shape,
                target_spacing_mm=self.target_spacing_mm,
                shift_mm=shift,
                cval_hu=self.hu_min,
            )
            img_norm = normalize_hu(img_w, self.hu_min, self.hu_max)

            if self.random_flips:
                for axis in (0, 1, 2):
                    if np.random.rand() < 0.5:
                        img_norm = np.flip(img_norm, axis=axis).copy()
                        mask_w = np.flip(mask_w, axis=axis).copy()

            if self.random_rot90:
                k_rot = int(np.random.randint(0, 4))
                if k_rot > 0:
                    img_norm = np.rot90(img_norm, k=k_rot, axes=(1, 2)).copy()
                    mask_w = np.rot90(mask_w, k=k_rot, axes=(1, 2)).copy()

            if self.hu_shift_std > 0:
                img_norm = img_norm + float(np.random.normal(0.0, self.hu_shift_std))
            if self.hu_noise_std > 0:
                img_norm = img_norm + np.random.normal(0.0, self.hu_noise_std, size=img_norm.shape).astype(np.float32)
            img_norm = np.clip(img_norm, 0.0, 1.0).astype(np.float32)
        else:
            img_norm = item["img_work_norm"]
            mask_w = item["mask_work"]

        x_in = attach_coord_channels(img_norm, use_coords=self.use_coord_channels)
        return {
            "image": torch.from_numpy(x_in),                 # (C, Z, Y, X)
            "mask": torch.from_numpy(mask_w[None, ...]),     # (1, Z, Y, X)
            "nodule_id": item["nodule_id"],
            "patient_id": item["patient_id"],
            "split": item["split"],
            "size_bin": item["size_bin"],
        }
