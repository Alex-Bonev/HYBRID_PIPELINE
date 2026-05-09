"""K-stage iterative depth-enhancement pipeline."""
from __future__ import annotations

from typing import overload

import torch
import torch.nn as nn

from .depth_backbone import DepthBackbone
from .enhance_net import EnhancementUNet

_DEFAULT_BETA = (0.8, 0.3, 0.2)  # R, G, B (red attenuates fastest underwater)


class IterativePipeline(nn.Module):
    """Alternates frozen depth estimation and depth-modulated enhancement.

    Each iteration:
        D_k = DepthBackbone(I_k)                              # (B, 1, H, W), [0, 1]
        T_k = exp(-beta * D_k)                                # per-channel transmission
        dI  = EnhancementUNet(I_k, D_k, T_k)                  # residual
        I_{k+1} = clamp(I_k + dI, 0, 1)

    Args:
        enhancement: the trainable enhancement U-Net.
        depth: the frozen depth backbone.
        num_stages: number of iterations K.
        beta_init: initial per-channel attenuation coefficients.
        beta_clamp: (min, max) range enforced after every optimizer step via
            ``clamp_beta_``.
    """

    def __init__(
        self,
        enhancement: EnhancementUNet,
        depth: DepthBackbone,
        num_stages: int = 3,
        beta_init: tuple[float, float, float] = _DEFAULT_BETA,
        beta_clamp: tuple[float, float] = (0.05, 3.0),
    ) -> None:
        super().__init__()
        if num_stages < 1:
            raise ValueError("num_stages must be >= 1")
        self.enhancement = enhancement
        self.depth = depth
        self.num_stages = num_stages
        self.beta = nn.Parameter(torch.tensor(beta_init, dtype=torch.float32))
        self._beta_clamp = beta_clamp

    def compute_transmission(self, depth: torch.Tensor) -> torch.Tensor:
        beta = self.beta.view(1, 3, 1, 1)
        return torch.exp(-beta * depth)

    def clamp_beta_(self) -> None:
        with torch.no_grad():
            self.beta.clamp_(min=self._beta_clamp[0], max=self._beta_clamp[1])

    @overload
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
    @overload
    def forward(
        self, x: torch.Tensor, return_intermediates: bool
    ) -> tuple[torch.Tensor, list[torch.Tensor]]: ...

    def forward(self, x: torch.Tensor, return_intermediates: bool = False):
        current = x
        intermediates: list[torch.Tensor] = []
        for _ in range(self.num_stages):
            depth = self.depth(current)
            transmission = self.compute_transmission(depth)
            residual = self.enhancement(current, depth, transmission)
            current = (current + residual).clamp(0.0, 1.0)
            intermediates.append(current)
        if return_intermediates:
            return current, intermediates
        return current
