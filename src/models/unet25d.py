"""Documented 2.5D U-Net fallback for VRAM-constrained environments.

Processes each axial slice with a 5-slice z-context window [z-2, z-1, z, z+1, z+2]
and reconstructs full 3D logit volumes identically shaped to LightweightUNet3D output,
preserving both loss arms and all Phase 3 audit metrics.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FallbackUNet25D(nn.Module):
    """2.5D multi-slice U-Net fallback accepting (B, 1, Z, Y, X) and outputting (B, 1, Z, Y, X)."""

    def __init__(
        self,
        in_slices: int = 5,
        base_channels: int = 12,
        dropout_p: float = 0.15,
        init_head_bias: float = -3.0,
    ) -> None:
        super().__init__()
        assert in_slices % 2 == 1, "in_slices must be odd"
        self.in_slices = in_slices
        self.pad_z = in_slices // 2
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        self.enc1 = ConvBlock2D(in_slices + 3, c1, dropout_p=0.0)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock2D(c1, c2, dropout_p=0.0)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock2D(c2, c3, dropout_p=dropout_p)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock2D(c3, c4, dropout_p=dropout_p)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock2D(c3 * 2, c3, dropout_p=dropout_p)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock2D(c2 * 2, c2, dropout_p=0.0)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock2D(c1 * 2, c1, dropout_p=0.0)

        self.head = nn.Conv2d(c1, 1, kernel_size=1)
        nn.init.constant_(self.head.bias, float(init_head_bias))

    def _forward_2d(self, x2d: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x2d)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, Z, Y, X) where C=4 ([HU, z, y, x]) or C=1 ([HU])
        b, c, z, y, w = x.shape
        x_hu = x[:, 0]  # (B, Z, Y, X)
        x_padded = F.pad(x_hu, (0, 0, 0, 0, self.pad_z, self.pad_z), mode="replicate")
        slabs = x_padded.unfold(dimension=1, size=self.in_slices, step=1)  # (B, Z, Y, X, in_slices)
        slabs = slabs.permute(0, 1, 4, 2, 3).contiguous().view(b * z, self.in_slices, y, w)
        if c >= 4:
            coords = x[:, 1:4].permute(0, 2, 1, 3, 4).contiguous().view(b * z, 3, y, w)
        else:
            coords = torch.zeros((b * z, 3, y, w), dtype=x.dtype, device=x.device)
        logits_2d = self._forward_2d(torch.cat([slabs, coords], dim=1))  # (B*Z, 1, Y, X)
        return logits_2d.view(b, z, 1, y, w).permute(0, 2, 1, 3, 4).contiguous()
