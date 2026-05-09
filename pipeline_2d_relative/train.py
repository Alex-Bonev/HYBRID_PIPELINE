"""Training entry point for the 2D iterative enhancement pipeline."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from tqdm import tqdm

from pipeline_2d_relative.dataset import Dataset2D
from pipeline_2d_relative.depth_backbone import DepthBackbone
from pipeline_2d_relative.enhance_net import EnhancementUNet
from pipeline_2d_relative.losses import CompositeLoss
from pipeline_2d_relative.metrics import psnr, ssim
from pipeline_2d_relative.pipeline import IterativePipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("2D pipeline training")
    p.add_argument("--data-root", type=str, default="pngdata")
    p.add_argument("--train-split", type=str, default="train")
    p.add_argument("--val-split", type=str, default="valid")
    p.add_argument("--output-dir", type=str, default="checkpoints/pipeline_2d")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--resize-w", type=int, default=640)
    p.add_argument("--resize-h", type=int, default=360)
    p.add_argument("--patch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-stages", type=int, default=3)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_pipeline(args, device):
    enhance = EnhancementUNet(base_channels=args.base_channels).to(device)
    depth = DepthBackbone.from_pretrained(device=device)
    pipe = IterativePipeline(enhance, depth, num_stages=args.num_stages).to(device)
    return pipe


def save_ckpt(path: Path, pipeline: IterativePipeline, optim, sched, epoch: int, best_psnr: float):
    torch.save(
        {
            "enhancement": pipeline.enhancement.state_dict(),
            "beta": pipeline.beta.detach().cpu(),
            "optim": optim.state_dict(),
            "sched": sched.state_dict(),
            "epoch": epoch,
            "best_psnr": best_psnr,
            "num_stages": pipeline.num_stages,
        },
        path,
    )


def load_ckpt(path: Path, pipeline: IterativePipeline, optim, sched):
    ckpt = torch.load(path, map_location="cpu")
    pipeline.enhancement.load_state_dict(ckpt["enhancement"])
    with torch.no_grad():
        pipeline.beta.copy_(ckpt["beta"].to(pipeline.beta.device))
    optim.load_state_dict(ckpt["optim"])
    sched.load_state_dict(ckpt["sched"])
    return ckpt["epoch"], ckpt["best_psnr"]


def evaluate(pipeline: IterativePipeline, loader: DataLoader, device) -> dict[str, float]:
    pipeline.eval()
    total_psnr = 0.0
    total_ssim = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["input"].to(device)
            y = batch["target"].to(device)
            out = pipeline(x)
            total_psnr += psnr(out, y).item()
            total_ssim += ssim(out, y).item()
            n += 1
    pipeline.train()
    return {"psnr": total_psnr / max(n, 1), "ssim": total_ssim / max(n, 1)}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    log_path = out_dir / "training_log.jsonl"

    train_ds = Dataset2D(
        root=args.data_root,
        split=args.train_split,
        resize=(args.resize_w, args.resize_h),
        patch_size=args.patch_size,
        augment=True,
    )
    val_ds = Dataset2D(
        root=args.data_root,
        split=args.val_split,
        resize=(args.resize_w, args.resize_h),
        patch_size=None,
        augment=False,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    pipeline = build_pipeline(args, device)
    loss_fn = CompositeLoss().to(device)
    trainable = list(pipeline.enhancement.parameters()) + [pipeline.beta]
    optim = Adam(trainable, lr=args.lr, betas=(0.9, 0.999))
    sched = CosineAnnealingWarmRestarts(optim, T_0=50, T_mult=1, eta_min=1e-6)

    start_epoch = 0
    best_psnr = -float("inf")
    if args.resume:
        start_epoch, best_psnr = load_ckpt(Path(args.resume), pipeline, optim, sched)
        start_epoch += 1

    for epoch in range(start_epoch, args.epochs):
        pipeline.train()
        t0 = time.time()
        running = {"total": 0.0, "rec": 0.0, "per": 0.0, "ssim": 0.0}
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for batch in pbar:
            x = batch["input"].to(device)
            y = batch["target"].to(device)
            optim.zero_grad(set_to_none=True)
            _, intermediates = pipeline(x, return_intermediates=True)
            losses = loss_fn(intermediates, y)
            losses["total"].backward()
            optim.step()
            pipeline.clamp_beta_()
            for k in running:
                running[k] += losses[k].item()
            pbar.set_postfix({k: f"{v:.4f}" for k, v in losses.items()})
        sched.step()

        train_summary = {k: v / len(train_loader) for k, v in running.items()}
        log_entry = {
            "epoch": epoch,
            "time_sec": time.time() - t0,
            "lr": sched.get_last_lr()[0],
            "train": train_summary,
            "beta": pipeline.beta.detach().cpu().tolist(),
        }

        if (epoch + 1) % args.val_every == 0 or epoch == args.epochs - 1:
            val = evaluate(pipeline, val_loader, device)
            log_entry["val"] = val
            if val["psnr"] > best_psnr:
                best_psnr = val["psnr"]
                save_ckpt(out_dir / "best.pth", pipeline, optim, sched, epoch, best_psnr)

        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            save_ckpt(out_dir / "latest.pth", pipeline, optim, sched, epoch, best_psnr)

        with log_path.open("a") as f:
            f.write(json.dumps(log_entry) + "\n")
        print(json.dumps(log_entry))


if __name__ == "__main__":
    main()
