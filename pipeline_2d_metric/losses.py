"""Composite loss: multi-stage L1 + LPIPS + SSIM (follows LFUIE paper §IV-E)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim as _ssim_fn


class MultiStageL1Loss(nn.Module):
    """Weighted L1 over a list of intermediate reconstructions vs. a single target."""

    def __init__(self, weights: Sequence[float] = (0.25, 0.5, 1.0)) -> None:
        super().__init__()
        self.register_buffer("weights", torch.tensor(list(weights), dtype=torch.float32))

    def forward(
        self, stages: Sequence[torch.Tensor], target: torch.Tensor
    ) -> torch.Tensor:
        if len(stages) != self.weights.numel():
            raise ValueError(
                f"got {len(stages)} stages but {self.weights.numel()} weights"
            )
        total = stages[0].new_zeros(())
        for w, s in zip(self.weights.tolist(), stages):
            total = total + w * F.l1_loss(s, target)
        return total


class SSIMLoss(nn.Module):
    """1 - SSIM on [0, 1] images using pytorch_msssim.

    Args:
        win_size: SSIM window (kernel size). Must be <= min(H, W).
    """

    def __init__(self, win_size: int = 11) -> None:
        super().__init__()
        self.win_size = win_size

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # data_range=1.0 because images are normalized to [0, 1]
        w = min(self.win_size, pred.shape[-2], pred.shape[-1])
        if w % 2 == 0:
            w -= 1
        w = max(w, 3)
        sim = _ssim_fn(pred, target, data_range=1.0, size_average=True, win_size=w)
        return 1.0 - sim


def _to_lpips_range(x: torch.Tensor) -> torch.Tensor:
    """LPIPS expects inputs in [-1, 1]."""
    return x * 2.0 - 1.0


class CompositeLoss(nn.Module):
    """L = L_rec(stages) + lambda_per * LPIPS(final, target) + lambda_ssim * SSIM loss.

    Args:
        lpips_model: any callable ``(a, b) -> scalar-like tensor``. Pass ``None``
            to construct the real ``lpips.LPIPS(net='vgg')`` lazily.
        lambda_per: perceptual loss weight (paper: 0.05).
        lambda_ssim: SSIM loss weight (paper: 0.01).
        stage_weights: multi-stage L1 weights for (I_1, I_2, I_3).
    """

    def __init__(
        self,
        lpips_model: Optional[nn.Module] = None,
        lambda_per: float = 0.05,
        lambda_ssim: float = 0.01,
        stage_weights: Sequence[float] = (0.25, 0.5, 1.0),
    ) -> None:
        super().__init__()
        self.rec = MultiStageL1Loss(stage_weights)
        self.ssim = SSIMLoss()
        if lpips_model is None:
            import lpips

            lpips_model = lpips.LPIPS(net="vgg", verbose=False)
            for p in lpips_model.parameters():
                p.requires_grad_(False)
        self.lpips = lpips_model
        self.lambda_per = lambda_per
        self.lambda_ssim = lambda_ssim

    def forward(
        self, stages: Sequence[torch.Tensor], target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        rec = self.rec(stages, target)
        final = stages[-1]
        lpips_val = self.lpips(_to_lpips_range(final), _to_lpips_range(target)).mean()
        per = self.lambda_per * lpips_val
        ssim_val = self.lambda_ssim * self.ssim(final, target)
        total = rec + per + ssim_val
        return {"total": total, "rec": rec, "per": per, "ssim": ssim_val}
