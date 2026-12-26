"""Lightweight patch-based 3D U-Net with Dropout3d for MC-Dropout uncertainty estimation."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        layers = [
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout3d(p=dropout_p))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LightweightUNet3D(nn.Module):
    """4-level 3D U-Net engineered for free Colab T4 (15 GB VRAM) and local CPU reproducibility."""

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 12,
        dropout_p: float = 0.15,
        init_head_bias: float = -3.0,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        self.enc1 = ConvBlock3D(in_channels, c1, dropout_p=0.0)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = ConvBlock3D(c1, c2, dropout_p=0.0)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = ConvBlock3D(c2, c3, dropout_p=dropout_p)
        self.pool3 = nn.MaxPool3d(2)

        self.bottleneck = ConvBlock3D(c3, c4, dropout_p=dropout_p)

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D(c3 * 2, c3, dropout_p=dropout_p)
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(c2 * 2, c2, dropout_p=0.0)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(c1 * 2, c1, dropout_p=0.0)

        self.head = nn.Conv3d(c1, 1, kernel_size=1)
        nn.init.constant_(self.head.bias, float(init_head_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)
