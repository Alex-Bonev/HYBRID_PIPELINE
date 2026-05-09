"""Paired center-view (03_03.png) dataset for LFUB underwater enhancement."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CENTER_VIEW = "03_03.png"
WATER_SUBDIR = "water_scene_lf_crop"
CLEAN_SUBDIR = "no_water_scene_lf_crop"


def _load_rgb(path: Path, size: tuple[int, int]) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize(size, Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class Dataset2D(Dataset):
    """Iterates scenes under ``<root>/<split>/*`` exposing paired center views.

    Each item: ``{"input": water_tensor, "target": clean_tensor, "scene": scene_name}``.

    Args:
        root: path to ``pngdata`` (or any directory containing ``<split>``).
        split: subdirectory name — typically ``train``, ``valid``, or ``train_small``.
        resize: ``(W, H)`` tuple, PIL convention. Default ``(640, 360)``.
        patch_size: if set and ``augment=True``, crop a random square of this side length.
        augment: if True, apply random crop + flip + 90° rotation.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        resize: tuple[int, int] = (640, 360),
        patch_size: int | None = None,
        augment: bool = False,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.resize = tuple(resize)
        self.patch_size = patch_size
        self.augment = augment

        split_root = self.root / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"split dir not found: {split_root}")

        scenes: list[tuple[str, Path, Path]] = []
        for scene_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
            water = scene_dir / WATER_SUBDIR / CENTER_VIEW
            clean = scene_dir / CLEAN_SUBDIR / CENTER_VIEW
            if water.is_file() and clean.is_file():
                scenes.append((scene_dir.name, water, clean))
        if not scenes:
            raise RuntimeError(f"no paired center views under {split_root}")
        self.scenes = scenes

    def __len__(self) -> int:
        return len(self.scenes)

    def _augment_pair(
        self, water: torch.Tensor, clean: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.patch_size is not None:
            _, h, w = water.shape
            ps = self.patch_size
            if ps > h or ps > w:
                raise ValueError(
                    f"patch_size={ps} is larger than image size ({h}, {w})"
                )
            top = random.randint(0, h - ps)
            left = random.randint(0, w - ps)
            water = water[:, top : top + ps, left : left + ps]
            clean = clean[:, top : top + ps, left : left + ps]
        if random.random() < 0.5:
            water = torch.flip(water, dims=[-1])
            clean = torch.flip(clean, dims=[-1])
        k = random.randint(0, 3)
        if k:
            water = torch.rot90(water, k=k, dims=[-2, -1])
            clean = torch.rot90(clean, k=k, dims=[-2, -1])
        return water, clean

    def __getitem__(self, idx: int) -> dict:
        scene_name, water_path, clean_path = self.scenes[idx]
        water = _load_rgb(water_path, self.resize)
        clean = _load_rgb(clean_path, self.resize)
        if self.augment:
            water, clean = self._augment_pair(water, clean)
        return {"input": water, "target": clean, "scene": scene_name}
