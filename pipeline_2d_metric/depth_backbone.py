"""Frozen Depth Anything v2 wrapper + per-image min-max normalization.

Two backends are supported:

* **Local DAv2 metric checkpoint** (default since 2026-05-01). Loads
  ``DepthAnythingV2`` from ``Depth-Anything-V2-main/metric_depth/`` and a
  ``.pth`` state dict. Output is metric depth in meters; we expose both
  ``forward_metric()`` (raw meters) and ``forward()`` (legacy per-image
  min-max normalized [0, 1]) so the IterativePipeline U-Net contract is
  unchanged.

* **HuggingFace** ``depth-anything/Depth-Anything-V2-Small-hf`` — the
  previous default. Kept commented out below so it can be swapped back
  without hunting through git history.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# --- Local DAv2 metric source path. -------------------------------------------
# The DAv2 source ships as a sibling directory whose name contains hyphens, so
# it cannot be imported as a Python package. Add the ``metric_depth`` folder to
# sys.path the first time this module loads. The package inside is named
# ``depth_anything_v2`` and is what we import below.
_DAV2_METRIC_DIR = (
    Path(__file__).resolve().parent.parent
    / "Depth-Anything-V2-main"
    / "metric_depth"
)
if str(_DAV2_METRIC_DIR) not in sys.path:
    sys.path.insert(0, str(_DAV2_METRIC_DIR))

from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402

# --- Defaults. ----------------------------------------------------------------
DEFAULT_LOCAL_METRIC_CHECKPOINT = (
    Path(__file__).resolve().parent.parent
    / "checkpoints"
    / "depth_anything_v2_metric_hypersim_vitb.pth"
)
DEFAULT_ENCODER = "vitb"
DEFAULT_MAX_DEPTH = 20.0

# Legacy HF default — uncomment to swap back.
# DEFAULT_HF_ID = "depth-anything/Depth-Anything-V2-Small-hf"

_MODEL_CONFIGS: dict[str, dict] = {
    "vits": {"encoder": "vits", "features": 64,  "out_channels": [48,   96,   192,  384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96,   192,  384,  768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256,  512,  1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}

_IMNET_MEAN = (0.485, 0.456, 0.406)
_IMNET_STD = (0.229, 0.224, 0.225)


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
    a single-channel tensor ``(B, 1, H, W)``. The default constructor is
    :meth:`from_local_metric`; legacy HF construction is kept commented out
    in :meth:`from_pretrained` for easy swap-back.
    """

    def __init__(self, model: nn.Module, device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.model = model
        self.device_ = torch.device(device)
        self.model.to(self.device_)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        # Set by from_local_metric so forward_metric can refuse on non-metric backbones.
        self._is_metric = False

    @classmethod
    def from_local_metric(
        cls,
        checkpoint_path: str | Path = DEFAULT_LOCAL_METRIC_CHECKPOINT,
        encoder: str = DEFAULT_ENCODER,
        max_depth: float = DEFAULT_MAX_DEPTH,
        device: str | torch.device = "cpu",
    ) -> "DepthBackbone":
        """Load a local DAv2 metric ``.pth`` (default backend).

        The checkpoint must be a plain ``state_dict`` matching the encoder
        config. Both raw ``state_dict`` and the wrapped ``{"model": ...}``
        format produced by the official ``train.py`` are accepted.
        """
        if encoder not in _MODEL_CONFIGS:
            raise ValueError(f"unknown encoder {encoder!r}; choose one of {list(_MODEL_CONFIGS)}")
        cfg = _MODEL_CONFIGS[encoder]
        model = DepthAnythingV2(**cfg, max_depth=max_depth)

        state = torch.load(str(checkpoint_path), map_location="cpu")
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        # Strip any DDP "module." prefixes left behind by the official script.
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)

        adapter = _LocalMetricAdapter(model)
        inst = cls(adapter, device=device)
        inst._is_metric = True
        return inst

    # @classmethod
    # def from_pretrained(
    #     cls,
    #     model_id: str = DEFAULT_HF_ID,
    #     device: str | torch.device = "cpu",
    #     cache_dir: Optional[str | Path] = None,
    # ) -> "DepthBackbone":
    #     """Legacy HuggingFace path. Re-enable to swap back to relative-depth DAv2-Small."""
    #     from transformers import AutoModelForDepthEstimation
    #
    #     hf = AutoModelForDepthEstimation.from_pretrained(model_id, cache_dir=cache_dir)
    #     adapter = _HFDepthAdapter(hf)
    #     return cls(adapter, device=device)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Compute per-image min-max normalized depth.

        Args:
            images: ``(B, 3, H, W)`` in [0, 1].
        Returns:
            ``(B, 1, H, W)`` in [0, 1]. For the metric backbone this is the
            metric output min-max normalized per image; structurally
            identical to the raw metric depth, scaled to [0, 1].
        """
        images = images.to(self.device_)
        raw = self.model(images)
        if raw.shape[-2:] != images.shape[-2:]:
            raw = F.interpolate(raw, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return normalize_depth(raw)

    @torch.no_grad()
    def forward_metric(self, images: torch.Tensor) -> torch.Tensor:
        """Return raw metric depth in meters (no min-max normalization).

        Only valid for backbones constructed via :meth:`from_local_metric`.
        Use this when you need real-world distances, e.g. for point-cloud
        export via ``Depth-Anything-V2-main/metric_depth/depth_to_pointcloud.py``.
        """
        if not self._is_metric:
            raise RuntimeError(
                "forward_metric() requires a metric backbone built with "
                "DepthBackbone.from_local_metric(...)."
            )
        images = images.to(self.device_)
        raw = self.model(images)
        if raw.shape[-2:] != images.shape[-2:]:
            raw = F.interpolate(raw, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return raw


class _LocalMetricAdapter(nn.Module):
    """Adapt the local DAv2 metric model to ``(B,3,H,W in [0,1]) -> (B,1,H,W in meters)``.

    DAv2 expects:
      * spatial dims divisible by 14 (DPT patch size); we resize internally
        and resize the prediction back so callers can pass any HxW.
      * ImageNet-normalized inputs; we apply mean/std internally so the
        :class:`DepthBackbone` contract (raw [0, 1] RGB) is unchanged.
    """

    def __init__(self, model: DepthAnythingV2) -> None:
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean", torch.tensor(_IMNET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(_IMNET_STD).view(1, 3, 1, 1), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        h14 = max(14, (h // 14) * 14)
        w14 = max(14, (w // 14) * 14)
        if (h, w) != (h14, w14):
            x_in = F.interpolate(x, size=(h14, w14), mode="bilinear", align_corners=False)
        else:
            x_in = x
        x_in = (x_in - self.mean.to(x_in.device)) / self.std.to(x_in.device)
        depth = self.model(x_in)  # (B, H', W') in meters
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        if depth.shape[-2:] != (h, w):
            depth = F.interpolate(depth, size=(h, w), mode="bilinear", align_corners=False)
        return depth


# class _HFDepthAdapter(nn.Module):
#     """Legacy HF adapter. Re-enable along with from_pretrained() to swap back."""
#
#     _IMNET_MEAN = (0.485, 0.456, 0.406)
#     _IMNET_STD = (0.229, 0.224, 0.225)
#
#     def __init__(self, hf_model: nn.Module) -> None:
#         super().__init__()
#         self.hf = hf_model
#         self.register_buffer(
#             "mean", torch.tensor(self._IMNET_MEAN).view(1, 3, 1, 1), persistent=False
#         )
#         self.register_buffer(
#             "std", torch.tensor(self._IMNET_STD).view(1, 3, 1, 1), persistent=False
#         )
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x = (x - self.mean.to(x.device)) / self.std.to(x.device)
#         out = self.hf(pixel_values=x)
#         depth = out.predicted_depth  # (B, H', W')
#         if depth.dim() == 3:
#             depth = depth.unsqueeze(1)
#         return depth
