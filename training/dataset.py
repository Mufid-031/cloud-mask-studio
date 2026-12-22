from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


def normalize_s2_l1c(arr_chw: np.ndarray) -> np.ndarray:
    """Normalize 13-band Sentinel-2 L1C array to float32 in [0.0, 1.5]."""
    arr = arr_chw.astype(np.float32, copy=False)
    if arr.size > 0 and float(np.nanmax(arr)) > 2.0:
        arr = arr / 10000.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.5, neginf=0.0)
    return np.clip(arr, 0.0, 1.5).astype(np.float32)


def discover_cloudsen12_pairs(data_root: Path) -> list[tuple[Path, Path]]:
    """Discover (L1C 13-band GeoTIFF, 4-class label GeoTIFF) pairs under CloudSEN12 high subset.

    Supports two common local layouts:
      1) data_root/<roi_id>/{S2L1C.tif, LABEL.tif} or similar naming
      2) data_root/images/*.tif and data_root/labels/*.tif (matched by filename stem)
    """
    images_dir = data_root / "images"
    labels_dir = data_root / "labels"
    if images_dir.is_dir() and labels_dir.is_dir():
        label_map = {p.stem: p for p in labels_dir.glob("*.tif*")}
        pairs: list[tuple[Path, Path]] = []
        for img_p in sorted(images_dir.glob("*.tif*")):
            lbl_p = label_map.get(img_p.stem)
            if lbl_p is not None:
                pairs.append((img_p, lbl_p))
        if pairs:
            return pairs

    # ROI subfolder layout (e.g., ROI_0001/S2L1C.tif + ROI_0001/LABEL_manual_hq.tif)
    pairs = []
    for roi_dir in sorted(data_root.iterdir()):
        if not roi_dir.is_dir():
            continue
        tifs = sorted(roi_dir.glob("*.tif*"))
        img_candidates = [p for p in tifs if "l1c" in p.name.lower() or "s2" in p.name.lower() or "image" in p.name.lower()]
        lbl_candidates = [p for p in tifs if "label" in p.name.lower() or "mask" in p.name.lower() or "hq" in p.name.lower()]
        if img_candidates and lbl_candidates:
            pairs.append((img_candidates[0], lbl_candidates[0]))
    return pairs


class CloudSEN12Dataset(Dataset):
    """PyTorch Dataset for CloudSEN12 L1C subset high (13 bands -> 4 cloud classes).

    Classes: 0 = Clear Sky, 1 = Thick Cloud, 2 = Thin Cloud, 3 = Cloud Shadow.
    Crops 509x509 patches to 256x256 (random crop for training, center crop for validation).
    """

    def __init__(
        self,
        pairs: list[tuple[Path, Path]],
        patch_size: int = 256,
        augment: bool = True,
        reader_fn: Callable[[Path, Path], tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self.pairs = pairs
        self.patch_size = patch_size
        self.augment = augment
        self.reader_fn = reader_fn

    def __len__(self) -> int:
        return len(self.pairs)

    def _read_pair(self, img_path: Path, lbl_path: Path) -> tuple[np.ndarray, np.ndarray]:
        if self.reader_fn is not None:
            return self.reader_fn(img_path, lbl_path)
        with rasterio.open(img_path) as src:
            img = src.read().astype(np.float32)
        with rasterio.open(lbl_path) as src:
            lbl = src.read(1).astype(np.int64)
        return img, lbl

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, lbl_path = self.pairs[idx]
        img, lbl = self._read_pair(img_path, lbl_path)

        if img.shape[0] != 13:
            raise ValueError(f"Expected 13 channels in {img_path}, got {img.shape[0]}")

        img = normalize_s2_l1c(img)
        _, h, w = img.shape
        ps = self.patch_size

        if h > ps and w > ps:
            if self.augment:
                top = int(np.random.randint(0, h - ps + 1))
                left = int(np.random.randint(0, w - ps + 1))
            else:
                top = (h - ps) // 2
                left = (w - ps) // 2
            img = img[:, top : top + ps, left : left + ps]
            lbl = lbl[top : top + ps, left : left + ps]
        elif h < ps or w < ps:
            pad_h = max(0, ps - h)
            pad_w = max(0, ps - w)
            img = np.pad(img, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
            lbl = np.pad(lbl, ((0, pad_h), (0, pad_w)), mode="reflect")

        if self.augment:
            k = int(np.random.randint(0, 4))
            if k:
                img = np.rot90(img, k, axes=(1, 2)).copy()
                lbl = np.rot90(lbl, k, axes=(0, 1)).copy()
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=2).copy()
                lbl = np.flip(lbl, axis=1).copy()
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=1).copy()
                lbl = np.flip(lbl, axis=0).copy()

        # Clamp invalid label IDs safely into [0, 3]
        lbl = np.clip(lbl, 0, 3).astype(np.int64)
        return torch.from_numpy(img), torch.from_numpy(lbl)
