# Hypersim Fine-Tune Update

## What and why

The 2D pipeline's depth backbone (Depth Anything v2 Small) was trained on
synthetic indoor scenes (Hypersim) and driving footage (VKITTI). It has
never seen an underwater image. The haze, color shift, and red-channel
extinction that the pipeline is trying to undo are exactly the cues a
depth estimator relies on — so the backbone's depth estimates are weakest
precisely where they matter most.

The fix: fine-tune the backbone on images that look like the ones it will
actually be called with at inference time. Since we don't have paired
(underwater RGB, ground-truth depth) data, we synthesize it:

1. Take clean indoor renders from Hypersim (which ship with exact metric depth).
2. Apply the pipeline's own image-formation model to each frame to produce
   a realistic synthetic underwater version.
3. Train the backbone to predict depth from the degraded image.

The fine-tuned weights are saved in Hugging Face format and drop directly
into the existing `DepthBackbone.from_pretrained()` call — no other code
changes.

---

## New directory: `pipeline_2d_relative/depth_finetune/`

```
pipeline_2d_relative/depth_finetune/
├── __init__.py
├── underwater_aug.py      # synthetic underwater image-formation model
├── loss.py                # affine-invariant L1 loss (MiDaS style)
├── dataset.py             # Hypersim dataset with on-the-fly degradation
├── download_hypersim.py   # streaming Hypersim downloader (size-capped)
├── train.py               # fine-tuning loop (single process, MPS/CUDA/CPU)
└── README.md              # condensed usage reference
```

### `underwater_aug.py`

Implements `I = T·J + (1−T)·A`, `T = exp(−β·D)` — the same physics model
the rest of the pipeline uses. Given a clean RGB frame and its metric depth,
it randomly samples:

- `β` — per-channel attenuation (red attenuates fastest in real water; red
  beta is drawn from a wider range than green/blue)
- `A` — per-channel veiling/background light (bluish-greenish)
- a depth scale factor (so the same β range produces plausible haze at many
  scene scales)

and outputs the degraded frame. Every training step samples fresh β and A,
so the model sees a wide spread of water conditions.

### `loss.py`

Affine-invariant L1 (MiDaS style). Per image:

1. Find the optimal scale `s` and shift `t` that align `pred` to `target`
   in a least-squares sense (closed form, masked pixels only).
2. Compute `mean |s·pred + t − target|` on those pixels.

This is the right loss for a relative-depth backbone whose raw output has no
fixed unit or sign convention. The pipeline already min-max normalizes the
backbone output, so only relative structure matters — not absolute metres.

### `dataset.py`

`HypersimUnderwater` walks `data/hypersim_subset/` (or any directory with
the same layout), pairs each `final_preview/frame.XXXX.color.jpg` with its
`geometry_hdf5/frame.XXXX.depth_meters.hdf5`, applies `UnderwaterAugment`
on the fly, and yields:

```python
{
    "image":      (3, H, W)   # synthetic underwater RGB, [0, 1]
    "clean":      (3, H, W)   # original clean render
    "depth":      (H, W)      # depth in metres, clamped to [0, max_depth_m]
    "valid_mask": (H, W)      # bool: finite depth, > 1mm, <= max_depth_m
    "beta":       (3,)        # the β that was sampled for this frame
    "A":          (3,)        # the A that was sampled
    "scene":      str
}
```

### `download_hypersim.py`

Streams only the two file types needed (RGB previews + depth HDF5s) out of
Apple's per-scene ZIP archives using HTTP Range requests. The full ZIPs are
2–15 GB each; we pull individual members, so actual disk usage is much
smaller.

Default scene list: first ~50 scenes from `ai_001` through `ai_005`
(bedrooms, kitchens, offices, living rooms — a good spread of geometry).

Resumable: existing files are skipped unless `--overwrite` is passed. The
`--max-bytes` budget counts only new bytes written in the current run (see
Gotcha below).

### `train.py`

Fine-tunes `depth-anything/Depth-Anything-V2-Small-hf` from Hugging Face.
Two learning-rate groups (matching official DAv2 convention):

- Pretrained backbone (DINOv2 encoder): LR `5e-6`
- DPT decoder + head: LR `5e-5` (10×)

Poly LR decay with exponent 0.9. Saves a Hugging Face checkpoint directory
after each epoch (`epoch_NNN/`) and a final one at `final/` on completion.
The `final/` dir is the one to point `from_pretrained` at.

---

## Data on disk

```
data/hypersim_subset/
└── ai_001_001/
    └── images/
        ├── scene_cam_00_final_preview/
        │   ├── frame.0000.color.jpg    (~200 KB each, tone-mapped preview)
        │   ├── frame.0001.color.jpg
        │   └── ...
        └── scene_cam_00_geometry_hdf5/
            ├── frame.0000.depth_meters.hdf5   (~1–3 MB each)
            ├── frame.0001.depth_meters.hdf5
            └── ...
```

Currently: **~1.8 GB across 48 scenes** (download still in progress as of
writing; target is ~22 GB / ~200+ scenes).

---

## Full workflow

### Step 1 — Download (run once; resumable)

```bash
.venv/bin/python -m pipeline_2d_relative.depth_finetune.download_hypersim \
    --out data/hypersim_subset \
    --max-bytes 22000000000
```

Flags:
- `--out`: where to write data (created if absent)
- `--max-bytes`: hard cap on newly-written bytes per run (default ~22 GiB)
- `--scenes ai_001_001 ai_002_003 ...`: override scene list
- `--cam 00`: which Hypersim camera to use (default `00`)
- `--overwrite`: re-download files that already exist

**Gotcha**: `--max-bytes` counts only bytes written in the current run. If
you cancel and resume, already-downloaded files are skipped for free — but
the budget resets. Lower the cap on the resume run if you need a hard total
limit. To check current disk usage: `du -sh data/hypersim_subset`.

### Step 2 — Fine-tune

```bash
.venv/bin/python -m pipeline_2d_relative.depth_finetune.train \
    --data-root data/hypersim_subset \
    --out checkpoints/dav2_underwater \
    --img-size 392 \
    --epochs 8 \
    --batch-size 2 \
    --lr 5e-6
```

Key flags:
- `--img-size`: must be divisible by 14 (DAv2's patch size). 392 = 28×14
  is a good MPS/laptop choice. Use 518 = 37×14 if you have a real GPU.
- `--epochs`: 8 is a reasonable starting point. Watch the val curve; stop
  earlier if it plateaus.
- `--smoke-steps N`: run exactly N optimizer steps then exit. Use for a
  quick sanity check before committing to a full run:

  ```bash
  .venv/bin/python -m pipeline_2d_relative.depth_finetune.train \
      --data-root data/hypersim_subset \
      --out checkpoints/dav2_smoke \
      --img-size 392 --batch-size 1 --smoke-steps 20
  ```

- `--max-samples N`: cap dataset size (useful with `--smoke-steps`).
- `--device mps|cuda|cpu`: defaults to auto-pick (mps if available).

Output structure:
```
checkpoints/dav2_underwater/
├── epoch_001/      # HF checkpoint after epoch 1
├── epoch_002/
├── ...
├── final/          # ← point from_pretrained at this
└── history.json    # train/val loss per epoch
```

### Step 3 — Plug in

Anywhere the pipeline constructs its depth backbone, pass the local dir
instead of the default HF model ID:

```python
from pipeline_2d_relative.depth_backbone import DepthBackbone

backbone = DepthBackbone.from_pretrained(
    "checkpoints/dav2_underwater/final",
    device="mps",
)
```

Everything else (`IterativePipeline`, `EnhancementUNet`, the per-image
min-max normalization) is unchanged. The fine-tuned model has the same
interface as the stock HF one.

To use the fine-tuned backbone when running inference:

```bash
# (if infer.py exposes a --depth-model flag — otherwise edit
#  the from_pretrained call in pipeline_2d_relative/depth_backbone.py directly)
.venv/bin/python -m pipeline_2d_relative.infer \
    --input custom_images/Fish_laser.JPG \
    --output outputs/Fish_laser_enhanced.png \
    --checkpoint checkpoints_2d/best.pth \
    --depth-model checkpoints/dav2_underwater/final \
    --depth-colormap gray
```

---

## Tests

The new modules have unit tests alongside the existing suite:

```bash
# just the new tests
.venv/bin/python -m pytest tests/pipeline_2d_relative/test_depth_finetune.py -v

# full suite (44 tests, all should pass)
.venv/bin/python -m pytest tests/ -v
```

Tests cover:
- `underwater_degrade`: zero β → output equals input; infinite depth → output
  equals A; output always in [0, 1]
- `UnderwaterAugment`: correct shapes; NaN depth handled; red β largest
- `affine_invariant_l1_loss`: zero when pred is affine transform of target;
  positive for uncorrelated pred; differentiable
- `HypersimUnderwater`: shapes, dtypes, valid_mask coverage, `--max-samples`

---

## Why this approach vs. just training on pngdata

The pngdata scenes have paired (underwater, clean) images but no ground-truth
depth. We could use DAv2 Large to generate pseudo-depth labels from the clean
renders and distill — but that bakes in whatever errors DAv2 Large makes on
clean indoor frames, and teaches nothing about underwater inputs.

The Hypersim approach instead teaches the backbone to see through synthetic
haze that is **generated by the same physics model the pipeline assumes**. The
mismatch between the synthetic haze distribution and real underwater is the
main risk — which is why the `UnderwaterAugment` samples β and A broadly
rather than using fixed values.
