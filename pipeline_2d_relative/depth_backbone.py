"""Frozen Depth Anything v2 wrapper + per-image min-max normalization.

The HuggingFace checkpoint ``depth-anything/Depth-Anything-V2-Small-hf`` is
loaded lazily via ``transformers.AutoModelForDepthEstimation``. For tests,
pass ``model=<nn.Module>`` to bypass the HF download.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_HF_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def normalize_depth(depth: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-image min-max normalize to [0, 1].

    Args:
        depth: ``(B, 1, H, W)`` tensor.
        eps: guard for constant-depth images.
    """
    if depth.dim() != 4:
        raise ValueError(f"expected (B, 1, H, W), got {tuple(depth.shape)}")
    flat = depth.flatten(start_dim=2)
    d_min = flat.min(dim=-1, keepdim=True).values.unsqueeze(-1)
    d_max = flat.max(dim=-1, keepdim=True).values.unsqueeze(-1)
    span = (d_max - d_min).clamp_min(eps)
    out = (depth - d_min) / span
    # if the image was constant, out is ~0; keep it as zeros (stable for downstream).
    return out


class DepthBackbone(nn.Module):
    """Wraps a depth-prediction model with frozen weights and no-grad forward.

    The wrapped model must accept ``(B, 3, H, W)`` RGB in [0, 1] and return
    a single-channel tensor ``(B, 1, H, W)``. The HF Depth Anything v2 model
    is adapted via :meth:`from_pretrained`.
    """

    def __init__(self, model: nn.Module, device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.model = model
        self.device_ = torch.device(device)
        self.model.to(self.device_)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_HF_ID,
        device: str | torch.device = "cpu",
        cache_dir: Optional[str | Path] = None,
    ) -> "DepthBackbone":
        from transformers import AutoModelForDepthEstimation

        hf = AutoModelForDepthEstimation.from_pretrained(model_id, cache_dir=cache_dir)
        adapter = _HFDepthAdapter(hf)
        return cls(adapter, device=device)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Compute normalized depth for a batch of images.

        Args:
            images: ``(B, 3, H, W)`` in [0, 1].
        Returns:
            ``(B, 1, H, W)`` in [0, 1], near = high values.
        """
        images = images.to(self.device_)
        raw = self.model(images)
        if raw.shape[-2:] != images.shape[-2:]:
            raw = F.interpolate(raw, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return normalize_depth(raw)


class _HFDepthAdapter(nn.Module):
    """Adapts an HF AutoModelForDepthEstimation to our (B,3,H,W)->(B,1,H,W) contract.

    Depth Anything v2 expects inputs normalized with ImageNet mean/std. This
    adapter handles that normalization internally so callers can pass raw [0, 1]
    RGB tensors.
    """

    _IMNET_MEAN = (0.485, 0.456, 0.406)
    _IMNET_STD = (0.229, 0.224, 0.225)

    def __init__(self, hf_model: nn.Module) -> None:
        super().__init__()
        self.hf = hf_model
        self.register_buffer(
            "mean", torch.tensor(self._IMNET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(self._IMNET_STD).view(1, 3, 1, 1), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        out = self.hf(pixel_values=x)
        depth = out.predicted_depth  # (B, H', W')
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        return depth
