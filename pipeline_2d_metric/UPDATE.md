# Metric Depth Update — Phase 1 + Phase 2

**Date:** 2026-05-01
**Status:** Phase 1 complete (model swap). Phase 2 complete (FLSea fine-tune implemented).

## What and why

Previous state: the pipeline depth backbone loaded the **relative**-depth
HF checkpoint `depth-anything/Depth-Anything-V2-Small-hf`, optionally
swapped for a Hypersim-synthetic-underwater fine-tune. Output had no
metric units — the U-Net just consumed min-max normalized structure.

Goal: get **actual metric depth in meters** out of the backbone, so
downstream consumers (point clouds, distance measurements, the vendored
`depth_to_pointcloud.py`) work without scale ambiguity. As a stepping
stone, we now load the official DAv2 **metric** Hypersim ViT-B
checkpoint locally instead of pulling DAv2-Small from Hugging Face.

The HF code path is preserved as commented blocks in
[pipeline_2d_metric/depth_backbone.py](pipeline_2d_metric/depth_backbone.py) so it can
be reactivated without git archaeology.

## What changed

### New default model
- **File on disk:** `depth_anything_v2_metric_hypersim_vitb.pth` in repo root (~390 MB).
- **Architecture:** ViT-B encoder + DPT decoder, trained with metric
  supervision on Hypersim by the DAv2 authors. Output is metric depth in
  meters, bounded to `[0, max_depth]` via a sigmoid-then-scale head.
- **Important caveat:** this is the **base** metric checkpoint. It was
  *not* fine-tuned on underwater data. Phase 2 (FLSea fine-tune) will
  improve underwater performance; for now, expect the same kind of
  domain-mismatch artifacts you saw before on underwater frames.

### Code changes

| File | Change |
|------|--------|
| [pipeline_2d_metric/depth_backbone.py](pipeline_2d_metric/depth_backbone.py) | Added `from_local_metric()` + `forward_metric()`. HF `from_pretrained` and `_HFDepthAdapter` commented out (intact for swap-back). Added `_LocalMetricAdapter` that handles ImageNet normalization and 14-divisible resize internally. |
| [pipeline_2d_metric/infer.py](pipeline_2d_metric/infer.py) | `--depth-model` now defaults to the local `.pth`. New flags: `--depth-encoder` (vits/vitb/vitl/vitg), `--depth-max` (max meters), `--save-metric` (write `<stem>_depth_meters.npy` of float32 meters). |
| [pipeline_2d_metric/depth_to_pointcloud.py](pipeline_2d_metric/depth_to_pointcloud.py) | **New.** Numpy-only PLY exporter; consumes a metric `.npy` + RGB image and writes a binary PLY. Drop-in replacement for the vendored open3d-based script (which doesn't run on Python 3.14 — see below). |

### `DepthBackbone` API

The pipeline contract is unchanged:

- `backbone(images)` — returns `(B, 1, H, W)` per-image min-max normalized to `[0, 1]`. Same as before. The `IterativePipeline` U-Net keeps working without modification.
- `backbone.forward_metric(images)` — **new.** Returns raw metric depth in meters, no normalization. Use this when real-world distances matter (point clouds, calibration, validation against GT).

Construction:

```python
from pipeline_2d_metric.depth_backbone import DepthBackbone

# default — loads depth_anything_v2_metric_hypersim_vitb.pth from repo root
backbone = DepthBackbone.from_local_metric(device="mps")

# explicit
backbone = DepthBackbone.from_local_metric(
    checkpoint_path="depth_anything_v2_metric_hypersim_vitb.pth",
    encoder="vitb",        # must match the .pth
    max_depth=20.0,        # must match training
    device="mps",
)
```

## Files involved

```
LFUIE-main/
├── depth_anything_v2_metric_hypersim_vitb.pth      # the new model weights
├── pipeline_2d_metric/
│   ├── depth_backbone.py                           # edited (HF commented, local metric default)
│   ├── infer.py                                    # edited (new flags, .npy writer)
│   └── depth_to_pointcloud.py                      # NEW (open3d-free PLY exporter)
├── Depth-Anything-V2-main/                         # vendored DAv2 source
│   └── metric_depth/
│       ├── depth_anything_v2/dpt.py                # DepthAnythingV2 model class (imported via sys.path)
│       └── depth_to_pointcloud.py                  # original (requires open3d; see below)
└── METRIC_DEPTH_UPDATE.md                          # this file
```

The local DAv2 source ships in a hyphenated directory
(`Depth-Anything-V2-main`) which can't be imported as a Python package.
[pipeline_2d_metric/depth_backbone.py](pipeline_2d_metric/depth_backbone.py) appends
`Depth-Anything-V2-main/metric_depth/` to `sys.path` at import time so
`from depth_anything_v2.dpt import DepthAnythingV2` resolves.

## CLI commands

> All commands assume the project venv at `.venv/`. If `.venv/bin/python` errors with "no such file", you've moved the venv — run with the absolute path or recreate.

### 1. Inference with metric depth

Default — loads the local `.pth` automatically, writes a colormapped depth PNG:

```bash
.venv/bin/python -m pipeline_2d_metric.infer \
    --input custom_images/Fish_laser.JPG \
    --output outputs/Fish_laser_metric.png \
    --checkpoint checkpoints_2d/best.pth
```

With raw metric depth `.npy` companion (needed for point clouds):

```bash
.venv/bin/python -m pipeline_2d_metric.infer \
    --input custom_images/Fish_laser.JPG \
    --output outputs/Fish_laser_metric.png \
    --checkpoint checkpoints_2d/best.pth \
    --save-metric \
    --depth-colormap turbo
```

Outputs:
- `outputs/Fish_laser_metric.png` — enhanced RGB
- `outputs/Fish_laser_metric_depth.png` — colormapped depth visualization
- `outputs/Fish_laser_metric_depth_meters.npy` — float32 metric depth, shape `(H, W)`, units = meters

Override the encoder/max_depth (must match the `.pth`):

```bash
.venv/bin/python -m pipeline_2d_metric.infer \
    --input custom_images/Fish_laser.JPG \
    --output outputs/Fish_laser_metric.png \
    --checkpoint checkpoints_2d/best.pth \
    --depth-model depth_anything_v2_metric_hypersim_vitb.pth \
    --depth-encoder vitb \
    --depth-max 20.0 \
    --save-metric
```

### 2. Point clouds (open3d-free)

Use [pipeline_2d_metric/depth_to_pointcloud.py](pipeline_2d_metric/depth_to_pointcloud.py) — works in your current Python 3.14 venv:

```bash
.venv/bin/python -m pipeline_2d_metric.depth_to_pointcloud \
    --rgb outputs/Fish_laser_metric.png \
    --depth-npy outputs/Fish_laser_metric_depth_meters.npy \
    --out outputs/Fish_laser_metric.ply \
    --fx 470.4 --fy 470.4
```

Useful flags:
- `--fx --fy` — pinhole focal lengths in pixels. Default 470.4 matches the DAv2 example. **Pass real intrinsics** if you have a calibrated camera, otherwise the PLY scale will be wrong (depth values are correct; only the X/Y projection is off).
- `--min-depth` / `--max-depth` — clip implausible distances (default 0.05–20 m).
- `--stride N` — subsample by N to thin a dense point cloud (default 1).

The output `.ply` is binary little-endian, viewable in MeshLab, CloudCompare, Blender, or any standard PLY viewer.

### 3. Vendored `depth_to_pointcloud.py` — DOES NOT RUN

```bash
# this fails on Python 3.14 because open3d has no 3.14 wheel yet (verified 2026-05-01)
cd Depth-Anything-V2-main/metric_depth
.venv/bin/python depth_to_pointcloud.py \
    --encoder vitb \
    --load-from ../../depth_anything_v2_metric_hypersim_vitb.pth \
    --max-depth 20 \
    --img-path ../../custom_images/Fish_laser.JPG \
    --outdir ../../outputs/pointclouds
# ModuleNotFoundError: No module named 'open3d'
```

To run the original instead of `pipeline_2d_metric/depth_to_pointcloud.py`, you'd need to:
- Spin up a separate venv on Python 3.11 or 3.12, then `pip install open3d torch transformers numpy opencv-python pillow`.
- Otherwise, prefer the open3d-free version above — it produces standard PLY that works with the same downstream tools.

## Swap-back to HuggingFace (relative-depth)

Two reversible blocks in [pipeline_2d_metric/depth_backbone.py](pipeline_2d_metric/depth_backbone.py) are commented out:
- `from_pretrained()` classmethod (lines marked "Legacy HuggingFace path")
- `_HFDepthAdapter` class

Uncomment both, then in [pipeline_2d_metric/infer.py](pipeline_2d_metric/infer.py) point `--depth-model` at an HF id (e.g. `depth-anything/Depth-Anything-V2-Small-hf` or your `checkpoints/dav2_underwater/final/` from the previous Hypersim-underwater run) and call `DepthBackbone.from_pretrained(...)` instead of `from_local_metric(...)`. The fine-tuned checkpoint at `checkpoints/dav2_underwater/final/` is unchanged on disk.

## Verification done

- ✅ `DepthAnythingV2` loads the `.pth` with `strict=True`, no missing or unexpected keys (239 total).
- ✅ Forward pass on a 392×392 random tensor: shape `(1, 392, 392)`, values look like meters.
- ✅ End-to-end inference on `custom_images/Fish_laser.JPG` produces enhanced RGB + colormap depth PNG + float32 `.npy` (range 1.43–2.74 m, plausible for a close-up).
- ✅ `pipeline_2d_metric/depth_to_pointcloud.py` produces a valid 230,400-point binary PLY in 1.8 s on CPU.
- ✅ All 44 existing tests still pass.

## Caveats

1. **No underwater fine-tune yet.** The metric checkpoint was trained on
   indoor renders only. Distances on real underwater frames may be
   systematically wrong (especially the haze-affected far field) until
   phase 2 is in place.
2. **Intrinsics are camera-specific.** The default `fx=fy=470.4` in
   `depth_to_pointcloud.py` is the DAv2 example value — replace with
   your camera's real focal length in pixels for a metrically correct
   point cloud.
3. **Inference resolution is 640×360 by default**, set in `infer.py`'s
   `--resize-w/--resize-h`. The metric depth `.npy` matches that
   resolution, not the original image's. Bump these flags if you need
   higher fidelity (must stay computer-friendly; not strictly required
   to be divisible by 14 — the adapter handles internal padding).
4. **Encoder size matters.** The current default (`vitb`) matches the
   `.pth` you imported. If you swap to a different DAv2 metric
   checkpoint, also pass the right `--depth-encoder` and `--depth-max`.

## Phase 2 — FLSea-Stereo metric fine-tune

Fine-tunes the metric backbone on real underwater imagery with dense stereo depth
ground truth, closing the domain gap from Hypersim (indoor renders) to open-water reef scenes.

### Dataset

**FLSea-Stereo** (Treibitz lab, University of Haifa) — stereo rig footage of
coral reefs with photogrammetric depth from Agisoft Metashape. Depth files are
float32 TIFF in metres; NaN encodes invalid pixels. Hosted on Kaggle at
`viseaonlab/flsea-stereo` (~5 GB zipped).

### New files

| File | Description |
|------|-------------|
| [pipeline_2d_metric/depth_finetune/download_flsea.py](pipeline_2d_metric/depth_finetune/download_flsea.py) | Kaggle-CLI downloader with manual fallback + layout verification. |
| [pipeline_2d_metric/depth_finetune/dataset.py](pipeline_2d_metric/depth_finetune/dataset.py) | `FLSeaStereo` dataset — walks tree, pairs by stem, loads TIFF depth as float32 metres, returns `{image, depth, valid_mask}`. |
| [pipeline_2d_metric/depth_finetune/train.py](pipeline_2d_metric/depth_finetune/train.py) | Single-process fine-tune script — SiLogLoss, AdamW two-LR-group, poly decay, `--resume`, `--smoke-steps`. Output `.pth` is a drop-in replacement for the Hypersim checkpoint. |
| [tests/pipeline_2d_metric/test_depth_finetune.py](tests/pipeline_2d_metric/test_depth_finetune.py) | 16 unit tests covering directory discovery, stem matching, dataset shapes/masks, SiLogLoss properties, and preprocess_and_forward resize logic. |

### Design notes

**Loss — SiLogLoss:** directly reuses the vendored
`Depth-Anything-V2-main/metric_depth/util/loss.py`. Supervises metric depth in
metres with no affine alignment step; `log(target) - log(pred)` punishes
relative errors equally across the depth range.

**Two LR groups:** backbone (`pretrained` layers) trains at `--lr` (default 5e-6);
DPT decoder/head trains at `--lr` × 10 (default 5e-5). This follows the official
DAv2 training script, and avoids thrashing the pretrained DINOv2 features.

**Poly LR decay:** `lr(t) = lr_0 × (1 − t/T)^0.9`, where T is total iterations.
Mirrors the official training schedule.

**Checkpoint format:** every epoch saves `epoch_NNN.pth` with
`{"model": state_dict, "optimizer": ..., "epoch": ..., "history": ...}`.
The `"model"` key is what `DepthBackbone.from_local_metric()` picks up — so any
epoch checkpoint or the final `final.pth` can be passed directly as `--depth-model`.

**Preprocessing in training loop:** ImageNet normalization + resize to nearest
multiple-of-14 happen inside `preprocess_and_forward()`, the same logic as
`_LocalMetricAdapter.forward()` but in gradient-tracking mode.

### Usage quick-start

```bash
# 1 download
.venv/bin/python -m pipeline_2d_metric.depth_finetune.download_flsea \
    --out data/flsea_stereo

# 2 fine-tune (start)
.venv/bin/python -m pipeline_2d_metric.depth_finetune.train \
    --data-root data/flsea_stereo \
    --checkpoint depth_anything_v2_metric_hypersim_vitb.pth \
    --out checkpoints/dav2_metric_flsea \
    --device mps

# 3 plug in fine-tuned weights
.venv/bin/python -m pipeline_2d_metric.infer \
    --input custom_images/Fish_laser.JPG \
    --output outputs/Fish_laser_flsea.png \
    --checkpoint checkpoints_2d/best.pth \
    --depth-model checkpoints/dav2_metric_flsea/final.pth \
    --save-metric
```

See [USAGE.md § FLSea fine-tune](../USAGE.md) for the full flag reference.



Running it:

# enhanced RGB + colormapped depth PNG
.venv/bin/python -m pipeline_2d_metric.infer \
    --input custom_images/Fish_laser.JPG \
    --output outputs/Fish_laser_flsea.png \
    --checkpoint checkpoints_2d/best.pth \
    --depth-model checkpoints/dav2_metric_flsea/epoch_001.pth \
    --device mps

# also write the raw float32 depth in metres as a .npy file
.venv/bin/python -m pipeline_2d_metric.infer \
    --input custom_images/Fish_laser.JPG \
    --output outputs/Fish_laser_flsea.png \
    --checkpoint checkpoints_2d/best.pth \
    --depth-model checkpoints/dav2_metric_flsea/epoch_001.pth \
    --save-metric \
    --device mps



Then to get a point cloud from the .npy:
.venv/bin/python -m pipeline_2d_metric.depth_to_pointcloud \
    --rgb outputs/Fish_laser_flsea.png \
    --depth-npy outputs/Fish_laser_flsea_depth_meters.npy \
    --out outputs/Fish_laser_flsea.ply \
    --fx 470.4 --fy 470.4


---

# Current important stuff


alexanderbonev@Alexanders-MacBook-Air LFUIE-main % caffeinate .venv/bin/python -m pipeline_2d_metric.infer \   
    --input custom_images/BlueParrot.JPG \    
    --output outputs/fused/BlueParrot_fused.png \                
    --checkpoint checkpoints_2d/best.pth \                        
    --fuse-relative \       
    --save-metric \
    --depth-model checkpoints/dav2_metric_flsea_full/epoch_007.pth \
    --device mps


### Convert to pointcloud
    .venv/bin/python -m pipeline_2d_metric.depth_to_pointcloud \
    --rgb outputs/fused/Fish_laser_fused.png \
    --depth-npy outputs/fused/Fish_laser_fused_depth_meters.npy \
    --out outputs/fused/Fish_laser_fused_points_correctfocal.ply \ 
    --fx 2917.34 --fy 2917.34


# Bash Script


./run_pipeline.sh {image name}.JPG



Optional overrides:
./run_pipeline.sh Fish_laser.JPG --fx {wtv} --fy {wtv} --device cpu
