"""Build a binary PLY point cloud from a metric depth map and an RGB image.

Stand-in for ``Depth-Anything-V2-main/metric_depth/depth_to_pointcloud.py``
that does not require ``open3d`` (which currently has no Python 3.14 wheel).
The math (pinhole back-projection) is identical:

    x_cam = (u - W/2) / fx * Z
    y_cam = (v - H/2) / fy * Z
    z_cam = Z

Inputs:
    --rgb       RGB image (any common format)
    --depth-npy float32 .npy of metric depth in meters, same H x W as the
                resized RGB used by ``pipeline_2d_metric.infer --save-metric``
    --out       output .ply file
    --fx, --fy  focal lengths in pixels (default 2917.34 to match the
                vendored DAv2 example; pass real intrinsics if known)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def write_ply_binary(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Write a binary little-endian PLY with x,y,z (float32) + r,g,b (uint8)."""
    n = points.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ])
    rec = np.empty(n, dtype=dtype)
    rec["x"] = points[:, 0]
    rec["y"] = points[:, 1]
    rec["z"] = points[:, 2]
    rec["r"] = colors[:, 0]
    rec["g"] = colors[:, 1]
    rec["b"] = colors[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        rec.tofile(f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rgb", type=Path, required=True)
    p.add_argument("--depth-npy", type=Path, required=True,
                   help="float32 .npy of metric depth in meters (e.g. from --save-metric)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fx", type=float, default=2917.34)
    p.add_argument("--fy", type=float, default=2917.34)
    p.add_argument("--max-depth", type=float, default=20.0,
                   help="drop points beyond this many meters (helps trim sky/background)")
    p.add_argument("--min-depth", type=float, default=0.05,
                   help="drop points closer than this many meters")
    p.add_argument("--stride", type=int, default=1,
                   help="subsample by this stride in both axes (1 = no subsampling)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    z = np.load(args.depth_npy).astype(np.float32)
    if z.ndim != 2:
        raise SystemExit(f"--depth-npy must be 2-D HxW, got {z.shape}")
    h, w = z.shape

    rgb = np.asarray(Image.open(args.rgb).convert("RGB").resize((w, h), Image.BILINEAR))

    if args.stride > 1:
        z = z[::args.stride, ::args.stride]
        rgb = rgb[::args.stride, ::args.stride]
        h, w = z.shape

    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u - w / 2.0) / args.fx * z
    y = (v - h / 2.0) / args.fy * z

    points = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    colors = rgb.reshape(-1, 3).astype(np.uint8)
    z_flat = z.reshape(-1)

    keep = (z_flat > args.min_depth) & (z_flat < args.max_depth) & np.isfinite(z_flat)
    points, colors = points[keep], colors[keep]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_ply_binary(args.out, points, colors)
    print(f"wrote {args.out} with {points.shape[0]:,} points")


if __name__ == "__main__":
    main()
