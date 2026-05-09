"""Generate side-by-side input | enhanced | depth | GT visualizations."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from pipeline_2d_relative.dataset import Dataset2D
from pipeline_2d_relative.depth_backbone import DepthBackbone
from pipeline_2d_relative.enhance_net import EnhancementUNet
from pipeline_2d_relative.pipeline import IterativePipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("2D pipeline visualization")
    p.add_argument("--data-root", type=str, default="pngdata")
    p.add_argument("--split", type=str, default="valid")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out-root", type=str, default="outputs/2d_viz")
    p.add_argument("--resize-w", type=int, default=640)
    p.add_argument("--resize-h", type=int, default=360)
    p.add_argument("--num-stages", type=int, default=3)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--device", type=str, default="mps")
    return p.parse_args()


def _to_img(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.squeeze(0).clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    return Image.fromarray((arr * 255).astype(np.uint8))


def _depth_to_img(depth: torch.Tensor) -> Image.Image:
    d = depth.squeeze().clamp(0, 1).cpu().numpy()
    rgb = np.stack([d, d, d], axis=-1)
    return Image.fromarray((rgb * 255).astype(np.uint8))


def grid(tiles: list[Image.Image], labels: list[str]) -> Image.Image:
    assert len(tiles) == len(labels)
    w, h = tiles[0].size
    pad = 24
    canvas = Image.new("RGB", (w * len(tiles), h + pad), (20, 20, 20))
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        canvas.paste(tile, (i * w, pad))
        draw = ImageDraw.Draw(canvas)
        draw.text((i * w + 8, 4), label, fill=(240, 240, 240))
    return canvas


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    enhance = EnhancementUNet(base_channels=args.base_channels).to(device)
    depth_bb = DepthBackbone.from_pretrained(device=device)
    pipe = IterativePipeline(enhance, depth_bb, num_stages=args.num_stages).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    enhance.load_state_dict(ckpt["enhancement"])
    with torch.no_grad():
        pipe.beta.copy_(ckpt["beta"].to(pipe.beta.device))
    pipe.eval()

    ds = Dataset2D(
        root=args.data_root,
        split=args.split,
        resize=(args.resize_w, args.resize_h),
        patch_size=None,
        augment=False,
    )
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for i in tqdm(range(len(ds))):
        sample = ds[i]
        x = sample["input"].unsqueeze(0).to(device)
        y = sample["target"].unsqueeze(0).to(device)
        with torch.no_grad():
            out = pipe(x)
            d_final = pipe.depth(out)
        panel = grid(
            [_to_img(x), _to_img(out), _depth_to_img(d_final), _to_img(y)],
            ["input (water)", "enhanced (I_K)", "depth (final)", "GT (no water)"],
        )
        panel.save(out_root / f"{sample['scene']}.png")


if __name__ == "__main__":
    main()
