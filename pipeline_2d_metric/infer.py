"""Single-image / directory inference for the 2D iterative pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from pipeline_2d_metric.depth_backbone import (
    DEFAULT_LOCAL_METRIC_CHECKPOINT,
    DEFAULT_ENCODER,
    DEFAULT_MAX_DEPTH,
    DepthBackbone,
    normalize_depth,
)
from pipeline_2d_metric.depth_fuser import DepthFuser
from pipeline_2d_metric.enhance_net import EnhancementUNet
from pipeline_2d_metric.pipeline import IterativePipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("2D pipeline inference")
    p.add_argument("--input", type=str, required=True, help="PNG file or directory")
    p.add_argument("--output", type=str, required=True, help="output file or directory")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--resize-w", type=int, default=640)
    p.add_argument("--resize-h", type=int, default=360)
    p.add_argument("--num-stages", type=int, default=3)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--device", type=str, default="mps")
    p.add_argument(
        "--depth-model", type=str, default=str(DEFAULT_LOCAL_METRIC_CHECKPOINT),
        help="path to a local DAv2 metric .pth (default: "
             "depth_anything_v2_metric_hypersim_vitb.pth in repo root)",
    )
    p.add_argument(
        "--depth-encoder", default=DEFAULT_ENCODER, choices=["vits", "vitb", "vitl", "vitg"],
        help="DAv2 encoder size matching the .pth (default: vitb)",
    )
    p.add_argument(
        "--depth-max", type=float, default=DEFAULT_MAX_DEPTH,
        help="max depth in meters used by the metric model (default: 20)",
    )
    p.add_argument(
        "--no-save-depth", action="store_true",
        help="skip writing the <stem>_depth.png companion (default: written)",
    )
    p.add_argument(
        "--depth-colormap", choices=["turbo", "gray"], default="turbo",
        help="colormap for the saved depth map (default: turbo)",
    )
    p.add_argument(
        "--save-metric", action="store_true",
        help="also write a <stem>_depth_meters.npy of float32 metric depth in meters",
    )
    p.add_argument(
        "--fuse-relative", action="store_true",
        help="affine-align a relative-depth model's output to the metric depth, "
             "producing a depth map with metric scale and sharper structure. "
             "Loads the relative DAv2 backbone in addition to the metric one.",
    )
    return p.parse_args()


def load_pipeline(args, device) -> IterativePipeline:
    enhance = EnhancementUNet(base_channels=args.base_channels).to(device)
    depth = DepthBackbone.from_local_metric(
        checkpoint_path=args.depth_model,
        encoder=args.depth_encoder,
        max_depth=args.depth_max,
        device=device,
    )
    pipe = IterativePipeline(enhance, depth, num_stages=args.num_stages).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    enhance.load_state_dict(ckpt["enhancement"])
    with torch.no_grad():
        pipe.beta.copy_(ckpt["beta"].to(pipe.beta.device))
    pipe.eval()
    return pipe


def load_fuser(pipe: IterativePipeline, args, device) -> DepthFuser:
    """Build a DepthFuser reusing pipe's metric backbone + a fresh relative backbone."""
    from pipeline_2d_relative.depth_backbone import DepthBackbone as RelBackbone
    relative = RelBackbone.from_pretrained(device=device)
    return DepthFuser(pipe.depth, relative, max_depth=args.depth_max)


def load_image(path: Path, size: tuple[int, int]) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize(size, Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def save_image(tensor: torch.Tensor, path: Path) -> None:
    arr = tensor.squeeze(0).clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    Image.fromarray((arr * 255).astype(np.uint8)).save(path)


# Polynomial fit to Google's "Turbo" colormap; near = warm/red, far = cool/blue.
# Source: https://gist.github.com/mikhailov-work/0d177465a8151eb6ede1768d51d476c7
_TURBO_R4 = np.array([0.13572138, 4.61539260, -42.66032258, 132.13108234])
_TURBO_G4 = np.array([0.09140261, 2.19418839, 4.84296658, -14.18503333])
_TURBO_B4 = np.array([0.10667330, 12.64194608, -60.58204836, 110.36276771])
_TURBO_R2 = np.array([-152.94239396, 59.28637943])
_TURBO_G2 = np.array([4.27729857, 2.82956604])
_TURBO_B2 = np.array([-89.90310912, 27.34824973])


def _turbo_colormap(t: np.ndarray) -> np.ndarray:
    """``t`` in [0, 1], shape (..., ). Returns (..., 3) in [0, 1]."""
    t = np.clip(t, 0.0, 1.0)
    v4 = np.stack([np.ones_like(t), t, t * t, t ** 3], axis=-1)
    v2 = np.stack([t ** 4, t ** 5], axis=-1)
    r = v4 @ _TURBO_R4 + v2 @ _TURBO_R2
    g = v4 @ _TURBO_G4 + v2 @ _TURBO_G2
    b = v4 @ _TURBO_B4 + v2 @ _TURBO_B2
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def save_depth(depth: torch.Tensor, path: Path, colormap: str = "turbo") -> None:
    d = depth.squeeze().clamp(0, 1).cpu().numpy()
    if colormap == "turbo":
        rgb = _turbo_colormap(d)
        Image.fromarray((rgb * 255).astype(np.uint8)).save(path)
    else:
        Image.fromarray((d * 255).astype(np.uint8)).save(path)


def run_single(
    pipe: IterativePipeline,
    src: Path,
    dst: Path,
    size,
    device,
    save_depth_flag: bool,
    depth_colormap: str = "turbo",
    save_metric_flag: bool = False,
    fuser: DepthFuser | None = None,
):
    x = load_image(src, size).to(device)
    with torch.no_grad():
        out = pipe(x)
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_image(out, dst)

    if fuser is not None:
        with torch.no_grad():
            d_fused = fuser.fuse(out)  # metres, metric scale + relative structure
        if save_depth_flag:
            save_depth(
                normalize_depth(d_fused),
                dst.with_suffix("").with_name(dst.stem + "_depth.png"),
                depth_colormap,
            )
        if save_metric_flag:
            np.save(
                dst.with_suffix("").with_name(dst.stem + "_depth_meters.npy"),
                d_fused.squeeze().cpu().numpy().astype(np.float32),
            )
        return

    if save_depth_flag:
        with torch.no_grad():
            d = pipe.depth(out)
        save_depth(d, dst.with_suffix("").with_name(dst.stem + "_depth.png"), depth_colormap)
    if save_metric_flag:
        with torch.no_grad():
            d_m = pipe.depth.forward_metric(out)
        np.save(
            dst.with_suffix("").with_name(dst.stem + "_depth_meters.npy"),
            d_m.squeeze().cpu().numpy().astype(np.float32),
        )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    pipe = load_pipeline(args, device)
    fuser = load_fuser(pipe, args, device) if args.fuse_relative else None
    size = (args.resize_w, args.resize_h)

    save_depth_flag = not args.no_save_depth
    src = Path(args.input)
    dst = Path(args.output)
    if src.is_file():
        run_single(
            pipe, src, dst, size, device, save_depth_flag, args.depth_colormap,
            args.save_metric, fuser,
        )
    elif src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in exts)
        for f in tqdm(files):
            run_single(
                pipe, f, dst / (f.stem + ".png"), size, device,
                save_depth_flag, args.depth_colormap, args.save_metric, fuser,
            )
    else:
        raise FileNotFoundError(src)


if __name__ == "__main__":
    main()
