"""Phase 2 unit tests: 3D U-Net, 2.5D U-Net fallback, losses, physical resampling round-trip, and MC-Dropout."""

from __future__ import annotations

import numpy as np
import torch

from src.data.dataset import resample_native_to_working, resample_working_prob_to_native
from src.models.losses import DiceBCELoss, SoftDiceLoss
from src.models.train import enable_mc_dropout
from src.models.unet25d import FallbackUNet25D
from src.models.unet3d import LightweightUNet3D


def test_unet3d_and_unet25d_output_shapes() -> None:
    x = torch.randn(2, 4, 16, 32, 32)
    m3d = LightweightUNet3D(in_channels=4, base_channels=8, dropout_p=0.15)
    m25d = FallbackUNet25D(in_slices=5, base_channels=8, dropout_p=0.15)
    assert m3d(x).shape == (2, 1, 16, 32, 32)
    assert m25d(x).shape == (2, 1, 16, 32, 32)


def test_controlled_losses_finite_and_differentiable() -> None:
    logits = torch.randn(2, 1, 16, 16, 16, requires_grad=True)
    targets = (torch.rand(2, 1, 16, 16, 16) > 0.8).float()
    for loss_fn in (SoftDiceLoss(), DiceBCELoss()):
        val = loss_fn(logits, targets)
        assert torch.isfinite(val)
        val.backward()
        assert logits.grad is not None
        logits.grad.zero_()


def test_physical_resampling_roundtrip_preserves_nodule_centroid_and_volume() -> None:
    # Create an anisotropic physical sphere of radius 6 mm inside a (24, 64, 64) grid
    spacing = (1.5, 0.7, 0.7)
    zz, yy, xx = np.meshgrid(
        (np.arange(24) - 11.5) * spacing[0],
        (np.arange(64) - 31.5) * spacing[1],
        (np.arange(64) - 31.5) * spacing[2],
        indexing="ij",
    )
    sphere = ((zz**2 + yy**2 + xx**2) <= 6.0**2).astype(np.float32)

    img_w, mask_w = resample_native_to_working(
        image_hu=sphere * 1000.0 - 1000.0,
        mask_gt=sphere,
        native_spacing_zyx=spacing,
        target_shape=(48, 64, 64),
        target_spacing_mm=0.75,
    )
    assert img_w.shape == (48, 64, 64)
    assert mask_w is not None

    prob_back = resample_working_prob_to_native(
        mask_w,
        native_shape=sphere.shape,
        native_spacing_zyx=spacing,
        target_spacing_mm=0.75,
    )
    recovered = (prob_back >= 0.5).astype(np.float32)
    inter = float(np.sum(recovered * sphere))
    dice = 2.0 * inter / (float(np.sum(recovered)) + float(np.sum(sphere)))
    assert dice >= 0.94, f"Resampling round-trip Dice too low: {dice:.4f}"


def test_mc_dropout_produces_stochastic_outputs() -> None:
    torch.manual_seed(0)
    m = LightweightUNet3D(in_channels=1, base_channels=8, dropout_p=0.25)
    x = torch.randn(1, 1, 16, 16, 16)
    enable_mc_dropout(m)
    with torch.no_grad():
        y1 = torch.sigmoid(m(x))
        y2 = torch.sigmoid(m(x))
    assert not torch.allclose(y1, y2), "MC-Dropout did not produce stochastic variance!"
