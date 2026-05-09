# 2D Iterative Depth-Enhancement Pipeline

Port of the LFUIE paper's depth↔enhancement progressive loop to monocular 2-D RGB
images. Uses Depth Anything v2 Small (frozen) as the depth backbone and a 4-level
U-Net with per-level DepthModBlocks as the trainable enhancement network.

**Design spec:** [../docs/superpowers/specs/2026-04-23-2d-iterative-depth-enhancement-design.md](../docs/superpowers/specs/2026-04-23-2d-iterative-depth-enhancement-design.md)
**Plan:** [../docs/superpowers/plans/2026-04-23-2d-iterative-depth-enhancement.md](../docs/superpowers/plans/2026-04-23-2d-iterative-depth-enhancement.md)

## Setup (one-time)

From the repo root, using the existing `.venv`:

```bash
./.venv/bin/python -m pip install -r pipeline_2d_relative/requirements.txt
```

The first depth-backbone load downloads Depth Anything v2 Small (~100 MB).

All commands below use the `python -m pipeline_2d_relative.<module>` form because the `.venv/bin/pip` and `.venv/bin/pytest` shebangs point at a stale absolute path — use `./.venv/bin/python -m ...` instead.

## Train

Full run on MPS (Apple Silicon):

```bash
./.venv/bin/python -m pipeline_2d_relative.train \
  --data-root pngdata \
  --output-dir checkpoints/pipeline_2d \
  --epochs 200 --batch-size 4 --patch-size 256 \
  --device mps
```

Resume:
```bash
./.venv/bin/python -m pipeline_2d_relative.train \
  --resume checkpoints/pipeline_2d/latest.pth --epochs 200 --device mps
```

Checkpoints land in `checkpoints/pipeline_2d/{best.pth, latest.pth, args.json, training_log.jsonl}`.
`best.pth` tracks best validation PSNR.

## Infer

Single image:
```bash
./.venv/bin/python -m pipeline_2d_relative.infer \
  --checkpoint checkpoints/pipeline_2d/best.pth \
  --input path/to/image.png \
  --output path/to/enhanced.png \
  --save-depth \
  --device mps
```

Directory:
```bash
./.venv/bin/python -m pipeline_2d_relative.infer \
  --checkpoint checkpoints/pipeline_2d/best.pth \
  --input path/to/dir --output path/to/out_dir --device mps
```

## Evaluate

```bash
./.venv/bin/python -m pipeline_2d_relative.evaluate \
  --data-root pngdata --split valid \
  --checkpoint checkpoints/pipeline_2d/best.pth \
  --output-json outputs/eval_2d.json \
  --device mps
```

Reports `mean_in_psnr`, `mean_out_psnr`, `delta_psnr`, `mean_out_ssim`, and per-scene metrics.

## Visualize

```bash
./.venv/bin/python -m pipeline_2d_relative.visualize \
  --data-root pngdata --split valid \
  --checkpoint checkpoints/pipeline_2d/best.pth \
  --out-root outputs/2d_viz --device mps
```

Produces one 4-tile PNG per scene: `input | enhanced | depth | GT`.

## Tests

```bash
./.venv/bin/python -m pytest tests/pipeline_2d_relative -v
```

## Troubleshooting

- **MPS OOM:** reduce `--batch-size` to 2, or `--patch-size` to 192.
- **Depth backbone download fails:** set `HF_HOME`, or pre-download with network access then run offline.
- **`ImportError: lpips`:** ensure `./.venv/bin/python -m pip install -r pipeline_2d_relative/requirements.txt` completed.
- **Non-divisible resolution:** the U-Net has 4 downsamples, so H and W must be multiples of 16. The default `640×360` works (the `_Up` block interpolates to match skip connections when needed).
- **Bash shebang errors:** use `./.venv/bin/python -m pip ...` instead of `./.venv/bin/pip ...` (the pip shebang is stale because the venv was moved).
