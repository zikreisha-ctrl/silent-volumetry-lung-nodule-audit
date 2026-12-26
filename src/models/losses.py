"""Controlled segmentation loss arms: Pure Soft Dice Loss vs. Dice + BCE calibration control."""

from __future__ import annotations

import torch
import torch.nn as nn


class SoftDiceLoss(nn.Module):
    """Per-sample Soft Dice Loss (primary mechanism under audit)."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = tuple(range(1, probs.ndim))
        intersection = torch.sum(probs * targets, dim=dims)
        denom = torch.sum(probs, dim=dims) + torch.sum(targets, dim=dims)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return torch.mean(1.0 - dice)


class DiceBCELoss(nn.Module):
    """Balanced Soft Dice + Binary Cross-Entropy loss (calibration control arm)."""

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.dice = SoftDiceLoss(smooth=smooth)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.dice_weight * self.dice(logits, targets) + self.bce_weight * self.bce(logits, targets)


def build_loss(arm: str, loss_cfg: dict) -> nn.Module:
    if arm == "dice":
        return SoftDiceLoss(smooth=float(loss_cfg["dice"]["smooth"]))
    if arm == "dice_bce":
        c = loss_cfg["dice_bce"]
        return DiceBCELoss(
            dice_weight=float(c["dice_weight"]),
            bce_weight=float(c["bce_weight"]),
            smooth=float(c["smooth"]),
        )
    raise ValueError(f"Unsupported loss arm '{arm}'. Expected 'dice' or 'dice_bce'.")
