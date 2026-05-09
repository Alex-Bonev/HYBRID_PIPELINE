"""Enhancement U-Net components.

Building blocks first (ResBlock, DepthModBlock); full network arrives in Task 5.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv3x3(in_c: int, out_c: int) -> nn.Conv2d:
    return nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)


class ResBlock(nn.Module):
    """Simple pre-activation residual block: x + Conv(ReLU(Conv(ReLU(x))))."""

    def __init__(self, channels: int, zero_init: bool = False) -> None:
        super().__init__()
        self.conv1 = _conv3x3(channels, channels)
        self.conv2 = _conv3x3(channels, channels)
        self.act = nn.ReLU(inplace=True)
        if zero_init:
            nn.init.zeros_(self.conv1.weight)
            nn.init.zeros_(self.conv1.bias)
            nn.init.zeros_(self.conv2.weight)
            nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(x))
        h = self.conv2(self.act(h))
        return x + h


class DepthModBlock(nn.Module):
    """Explicit Modulation block (LFUIE paper §IV-C).

    Produces per-channel modulation weights ``theta`` from depth and applies
    ``F_out = F * (1 + theta) + F``.
    """

    def __init__(self, feature_channels: int, zero_init: bool = False) -> None:
        super().__init__()
        self.conv = _conv3x3(1, feature_channels)
        if zero_init:
            nn.init.zeros_(self.conv.weight)
            nn.init.zeros_(self.conv.bias)

    def forward(self, features: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        if depth.shape[-2:] != features.shape[-2:]:
            depth = F.interpolate(
                depth, size=features.shape[-2:], mode="bilinear", align_corners=False
            )
        theta = self.conv(depth)
        return features * (1.0 + theta) + features


class _Down(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1)
        self.block1 = ResBlock(out_c)
        self.block2 = ResBlock(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.block1(x)
        x = self.block2(x)
        return x


class _Up(nn.Module):
    def __init__(self, in_c: int, skip_c: int, out_c: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2)
        self.fuse = nn.Conv2d(out_c + skip_c, out_c, kernel_size=1)
        self.block1 = ResBlock(out_c)
        self.block2 = ResBlock(out_c)
        self.dmod = DepthModBlock(out_c)

    def forward(
        self, x: torch.Tensor, skip: torch.Tensor, depth: torch.Tensor
    ) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.fuse(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.dmod(x, depth)
        return x


class EnhancementUNet(nn.Module):
    """4-level U-Net with DepthModBlock at every decoder level.

    Input channels are 7 = RGB (3) + depth (1) + transmission (3).
    Output is a 3-channel residual that the caller should add to the input RGB
    and clamp to [0, 1].
    """

    def __init__(
        self,
        in_channels: int = 7,
        out_channels: int = 3,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        )

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            ResBlock(c1),
            ResBlock(c1),
        )
        self.down1 = _Down(c1, c2)
        self.down2 = _Down(c2, c3)
        self.down3 = _Down(c3, c4)
        self.bottleneck = nn.Sequential(ResBlock(c4), ResBlock(c4))

        self.up3 = _Up(c4, c3, c3)
        self.up2 = _Up(c3, c2, c2)
        self.up1 = _Up(c2, c1, c1)

        self.head = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1)

    def forward(
        self,
        image: torch.Tensor,
        depth: torch.Tensor,
        transmission: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([image, depth, transmission], dim=1)
        s1 = self.stem(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        s4 = self.down3(s3)
        b = self.bottleneck(s4)
        u3 = self.up3(b, s3, depth)
        u2 = self.up2(u3, s2, depth)
        u1 = self.up1(u2, s1, depth)
        return self.head(u1)
