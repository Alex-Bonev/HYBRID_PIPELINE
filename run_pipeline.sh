#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 <image_filename> [--fx <val>] [--fy <val>] [--device <val>]"
    echo "  image_filename   File inside custom_images/ (e.g. BlueParrot.JPG)"
    echo "  --fx             Focal length x in pixels (default: 470.4)"
    echo "  --fy             Focal length y in pixels (default: 470.4)"
    echo "  --device         Torch device (default: mps)"
    exit 1
}

[[ $# -lt 1 ]] && usage

IMAGE_FILE="$1"
shift

FX=2917.34
FY=2917.34
DEVICE=mps

while [[ $# -gt 0 ]]; do
    case "$1" in
        --fx)     FX="$2";     shift 2 ;;
        --fy)     FY="$2";     shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; usage ;;
    esac
done

INPUT="custom_images/${IMAGE_FILE}"
[[ ! -f "$INPUT" ]] && { echo "Error: '$INPUT' not found."; exit 1; }

STEM="${IMAGE_FILE%.*}"
OUT_DIR="outputs/${STEM}"
mkdir -p "$OUT_DIR"

FUSED_PNG="${OUT_DIR}/${STEM}_fused.png"
DEPTH_NPY="${OUT_DIR}/${STEM}_fused_depth_meters.npy"
POINTCLOUD_PLY="${OUT_DIR}/${STEM}_fused_points.ply"

echo "==> Running inference on $INPUT"
.venv/bin/python -m pipeline_2d_metric.infer \
    --input "$INPUT" \
    --output "$FUSED_PNG" \
    --checkpoint checkpoints/pipeline_2d/best.pth \
    --fuse-relative \
    --save-metric \
    --depth-model checkpoints/dav2_metric_flsea_full/epoch_007.pth \
    --device "$DEVICE"

[[ -f "$DEPTH_NPY" ]] || { echo "Error: expected depth file not found: $DEPTH_NPY"; exit 1; }

echo "==> Generating point cloud from $DEPTH_NPY"
.venv/bin/python -m pipeline_2d_metric.depth_to_pointcloud \
    --rgb "$FUSED_PNG" \
    --depth-npy "$DEPTH_NPY" \
    --out "$POINTCLOUD_PLY" \
    --fx "$FX" \
    --fy "$FY"

echo "==> Done. Outputs in $OUT_DIR/"
ls -lh "$OUT_DIR/"
