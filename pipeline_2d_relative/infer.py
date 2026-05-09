"""Single-image / directory inference for the 2D iterative pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from pipeline_2d_relative.depth_backbone import DepthBackbone
from pipeline_2d_relative.enhance_net import EnhancementUNet
from pipeline_2d_relative.pipeline import IterativePipeline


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
        "--depth-model", type=str, default=None,
        help="local fine-tuned checkpoint dir (e.g. checkpoints/dav2_underwater/final) "
             "or HF model ID; defaults to the stock depth-anything/Depth-Anything-V2-Small-hf",
    )
    p.add_argument(
        "--no-save-depth", action="store_true",
        help="skip writing the <stem>_depth.png companion (default: written)",
    )
    p.add_argument(
        "--depth-colormap", choices=["turbo", "gray"], default="turbo",
        help="colormap for the saved depth map (default: turbo)",
    )
    return p.parse_args()


def load_pipeline(args, device) -> IterativePipeline:
    enhance = EnhancementUNet(base_channels=args.base_channels).to(device)
    depth_model_id = args.depth_model or "depth-anything/Depth-Anything-V2-Small-hf"
    depth = DepthBackbone.from_pretrained(model_id=depth_model_id, device=device)
    pipe = IterativePipeline(enhance, depth, num_stages=args.num_stages).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    enhance.load_state_dict(ckpt["enhancement"])
    with torch.no_grad():
        pipe.beta.copy_(ckpt["beta"].to(pipe.beta.device))
    pipe.eval()
    return pipe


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
):
    x = load_image(src, size).to(device)
    with torch.no_grad():
        out = pipe(x)
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_image(out, dst)
    if save_depth_flag:
        with torch.no_grad():
            d = pipe.depth(out)
        save_depth(d, dst.with_suffix("").with_name(dst.stem + "_depth.png"), depth_colormap)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    pipe = load_pipeline(args, device)
    size = (args.resize_w, args.resize_h)

    save_depth_flag = not args.no_save_depth
    src = Path(args.input)
    dst = Path(args.output)
    if src.is_file():
        run_single(pipe, src, dst, size, device, save_depth_flag, args.depth_colormap)
    elif src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in exts)
        for f in tqdm(files):
            run_single(
                pipe, f, dst / (f.stem + ".png"), size, device,
                save_depth_flag, args.depth_colormap,
            )
    else:
        raise FileNotFoundError(src)


if __name__ == "__main__":
    main()
