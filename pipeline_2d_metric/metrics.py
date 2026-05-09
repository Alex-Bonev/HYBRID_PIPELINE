"""PSNR / SSIM helpers for images in [0, 1]."""
from __future__ import annotations

import torch
from pytorch_msssim import ssim as _ssim_fn


def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Peak signal-to-noise ratio. Returns ``inf`` when pred == target.

    Args:
        pred, target: ``(B, C, H, W)`` tensors on the same device.
    """
    mse = torch.mean((pred - target) ** 2)
    if mse.item() == 0:
        return torch.tensor(float("inf"))
    return 10.0 * torch.log10(torch.tensor(data_range**2) / mse)


def ssim(
    pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0
) -> torch.Tensor:
    """SSIM with a safe window size (auto-clipped to image size)."""
    h = min(pred.shape[-2], pred.shape[-1])
    w = min(11, h)
    if w % 2 == 0:
        w -= 1
    w = max(w, 3)
    return _ssim_fn(pred, target, data_range=data_range, size_average=True, win_size=w)
