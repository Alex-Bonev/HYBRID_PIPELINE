"""Evaluate a trained 2D pipeline checkpoint on a paired split (PSNR/SSIM)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from pipeline_2d_relative.dataset import Dataset2D
from pipeline_2d_relative.depth_backbone import DepthBackbone
from pipeline_2d_relative.enhance_net import EnhancementUNet
from pipeline_2d_relative.metrics import psnr, ssim
from pipeline_2d_relative.pipeline import IterativePipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("2D pipeline evaluation")
    p.add_argument("--data-root", type=str, default="pngdata")
    p.add_argument("--split", type=str, default="valid")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--resize-w", type=int, default=640)
    p.add_argument("--resize-h", type=int, default=360)
    p.add_argument("--num-stages", type=int, default=3)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--output-json", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    enhance = EnhancementUNet(base_channels=args.base_channels).to(device)
    depth = DepthBackbone.from_pretrained(device=device)
    pipe = IterativePipeline(enhance, depth, num_stages=args.num_stages).to(device)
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
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    per_scene = []
    total_in_psnr = 0.0
    total_out_psnr = 0.0
    total_out_ssim = 0.0
    n = 0
    with torch.no_grad():
        for batch in tqdm(loader):
            x = batch["input"].to(device)
            y = batch["target"].to(device)
            out = pipe(x)
            in_psnr = psnr(x, y).item()
            out_psnr = psnr(out, y).item()
            out_ssim = ssim(out, y).item()
            per_scene.append(
                {"scene": batch["scene"][0], "in_psnr": in_psnr,
                 "out_psnr": out_psnr, "out_ssim": out_ssim}
            )
            total_in_psnr += in_psnr
            total_out_psnr += out_psnr
            total_out_ssim += out_ssim
            n += 1

    summary = {
        "n_scenes": n,
        "mean_in_psnr": total_in_psnr / n,
        "mean_out_psnr": total_out_psnr / n,
        "mean_out_ssim": total_out_ssim / n,
        "delta_psnr": (total_out_psnr - total_in_psnr) / n,
        "per_scene": per_scene,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "per_scene"}, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
