"""Affine fusion of metric and relative depth.

The metric backbone provides absolute depth in metres but with poor structural
detail; the relative backbone is sharp around object boundaries but
scale-ambiguous. This module aligns the relative depth to the metric depth via
a per-image least-squares affine fit, producing a depth map with the metric
model's scale and the relative model's structure.
"""
from __future__ import annotations

import torch


def affine_align(
    d_metric: torch.Tensor,
    d_relative: torch.Tensor,
    max_depth: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-image affine align d_relative to d_metric, clamp to [0, max_depth]."""
    if d_metric.shape != d_relative.shape:
        raise ValueError(
            f"shape mismatch: d_metric {tuple(d_metric.shape)} "
            f"vs d_relative {tuple(d_relative.shape)}"
        )
    if d_metric.dim() != 4:
        raise ValueError(f"expected (B, 1, H, W), got {tuple(d_metric.shape)}")

    flat_m = d_metric.flatten(start_dim=2)        # (B, 1, N)
    flat_r = d_relative.flatten(start_dim=2)      # (B, 1, N)
    mean_m = flat_m.mean(dim=-1, keepdim=True)
    mean_r = flat_r.mean(dim=-1, keepdim=True)
    var_r = (flat_r - mean_r).pow(2).mean(dim=-1, keepdim=True)
    cov = ((flat_r - mean_r) * (flat_m - mean_m)).mean(dim=-1, keepdim=True)
    a = cov / var_r.clamp_min(eps)
    b = mean_m - a * mean_r
    a = a.unsqueeze(-1)  # (B, 1, 1, 1)
    b = b.unsqueeze(-1)
    aligned = a * d_relative + b
    # If d_relative is (near-)constant for a given image, the fit is undefined
    # and we fall back to the raw metric depth for that image.
    degenerate = (var_r < eps).unsqueeze(-1)      # (B, 1, 1, 1)
    aligned = torch.where(degenerate, d_metric, aligned)
    return aligned.clamp(0.0, max_depth)


class DepthFuser:
    """Run metric + relative backbones and return affine-aligned metric depth."""

    def __init__(
        self,
        metric_backbone,
        relative_backbone,
        max_depth: float = 20.0,
    ) -> None:
        self.metric = metric_backbone
        self.relative = relative_backbone
        self.max_depth = max_depth

    @torch.no_grad()
    def fuse(self, images: torch.Tensor) -> torch.Tensor:
        d_m = self.metric.forward_metric(images)
        d_r = self.relative(images)
        return affine_align(d_m, d_r, max_depth=self.max_depth)
