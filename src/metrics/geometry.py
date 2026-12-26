"""Physical-space 3D geometry primitives for lung nodule volumetry and boundary analysis.

Canonical 3D array axis convention throughout this repository: (Z, Y, X)
Canonical physical spacing convention passed to functions: (spacing_z_mm, spacing_y_mm, spacing_x_mm)
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt


def validate_physical_spacing(spacing_zyx_mm: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Assert that physical voxel spacing (sz, sy, sx) is finite and strictly positive."""
    if len(spacing_zyx_mm) != 3:
        raise ValueError(f"Expected 3 spacing values (z, y, x), got {len(spacing_zyx_mm)}")
    sz, sy, sx = (float(spacing_zyx_mm[0]), float(spacing_zyx_mm[1]), float(spacing_zyx_mm[2]))
    for name, val in (("spacing_z_mm", sz), ("spacing_y_mm", sy), ("spacing_x_mm", sx)):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid physical spacing {name}={val}; must be finite and > 0.")
    return (sz, sy, sx)


def voxel_volume_mm3(spacing_zyx_mm: Tuple[float, float, float]) -> float:
    """Return physical volume of a single voxel in mm^3."""
    sz, sy, sx = validate_physical_spacing(spacing_zyx_mm)
    return sz * sy * sx


def compute_physical_volume_mm3(
    mask_zyx: np.ndarray,
    spacing_zyx_mm: Tuple[float, float, float],
) -> float:
    """Compute physical 3D volume (mm^3) = foreground voxel count * (sx * sy * sz)."""
    if mask_zyx.ndim != 3:
        raise ValueError(f"Expected 3D mask (Z, Y, X), got shape {mask_zyx.shape}")
    v_vox = voxel_volume_mm3(spacing_zyx_mm)
    n_fg = int(np.count_nonzero(mask_zyx > 0))
    return float(n_fg) * v_vox


def compute_equivalent_diameter_mm(volume_mm3: float) -> float:
    """Compute equivalent spherical diameter (mm) = (6 * V / pi)^(1/3)."""
    if not math.isfinite(volume_mm3) or volume_mm3 < 0.0:
        raise ValueError(f"volume_mm3 must be finite and >= 0, got {volume_mm3}")
    if volume_mm3 == 0.0:
        return 0.0
    return float((6.0 * volume_mm3 / math.pi) ** (1.0 / 3.0))


def assign_size_bin(equivalent_diameter_mm: float) -> str:
    """Stratify nodule into clinical size bins: <6mm, 6-10mm, >10mm."""
    if not math.isfinite(equivalent_diameter_mm) or equivalent_diameter_mm < 0.0:
        raise ValueError(f"Invalid diameter {equivalent_diameter_mm}")
    if equivalent_diameter_mm < 6.0:
        return "<6mm"
    if equivalent_diameter_mm <= 10.0:
        return "6-10mm"
    return ">10mm"


def compute_signed_distance_mm(
    mask_zyx: np.ndarray,
    spacing_zyx_mm: Tuple[float, float, float],
) -> np.ndarray:
    """Compute 3D physical signed distance transform (mm) from ground-truth boundary.

    Convention:
      - Negative (< 0) strictly inside foreground mask: -EDT(mask)
      - Positive (> 0) strictly outside foreground mask: +EDT(~mask)
      - Magnitude |sdf| gives exact 3D Euclidean distance in mm using real physical spacing.
    """
    if mask_zyx.ndim != 3:
        raise ValueError(f"Expected 3D mask (Z, Y, X), got shape {mask_zyx.shape}")
    sz, sy, sx = validate_physical_spacing(spacing_zyx_mm)
    fg = mask_zyx > 0
    if not np.any(fg):
        raise ValueError("Cannot compute signed distance transform for an empty ground-truth mask.")
    if np.all(fg):
        raise ValueError("Cannot compute signed distance transform for an all-foreground mask.")

    dist_out = distance_transform_edt(~fg, sampling=(sz, sy, sx)).astype(np.float32)
    dist_in = distance_transform_edt(fg, sampling=(sz, sy, sx)).astype(np.float32)
    return dist_out - dist_in


def compute_physical_surface_area_mm2(
    mask_zyx: np.ndarray,
    spacing_zyx_mm: Tuple[float, float, float],
) -> float:
    """Compute exact 3D voxel-boundary surface area (mm^2) using physical face areas.

    Exposed faces perpendicular to Z have area (sx * sy), perpendicular to Y have (sx * sz),
    and perpendicular to X have (sy * sz). Includes faces on array boundaries if mask touches edge.
    """
    if mask_zyx.ndim != 3:
        raise ValueError(f"Expected 3D mask (Z, Y, X), got shape {mask_zyx.shape}")
    sz, sy, sx = validate_physical_spacing(spacing_zyx_mm)
    fg = (mask_zyx > 0)
    if not np.any(fg):
        return 0.0

    padded = np.pad(fg, pad_width=1, mode="constant", constant_values=False)
    faces_z = int(np.count_nonzero(padded[1:, 1:-1, 1:-1] != padded[:-1, 1:-1, 1:-1]))
    faces_y = int(np.count_nonzero(padded[1:-1, 1:, 1:-1] != padded[1:-1, :-1, 1:-1]))
    faces_x = int(np.count_nonzero(padded[1:-1, 1:-1, 1:] != padded[1:-1, 1:-1, :-1]))

    area_mm2 = faces_z * (sx * sy) + faces_y * (sx * sz) + faces_x * (sy * sz)
    return float(area_mm2)


def compute_surface_to_volume_ratio(
    mask_zyx: np.ndarray,
    spacing_zyx_mm: Tuple[float, float, float],
) -> float:
    """Compute physical surface-to-volume ratio (mm^-1)."""
    vol = compute_physical_volume_mm3(mask_zyx, spacing_zyx_mm)
    if vol <= 0.0:
        return float("nan")
    area = compute_physical_surface_area_mm2(mask_zyx, spacing_zyx_mm)
    return float(area / vol)
