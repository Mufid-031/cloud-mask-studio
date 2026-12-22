from pathlib import Path
import sys

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin
from torch.utils.data import DataLoader

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))

from dataset import CloudSEN12Dataset, discover_cloudsen12_pairs  # noqa: E402
from losses import CombinedFocalDiceLoss  # noqa: E402
from metrics import SegmentationMeter  # noqa: E402
from train_unet_cloudsen12 import build_model, evaluate, train_one_epoch  # noqa: E402


def _write_dummy_cloudsen12(root: Path, count: int = 4) -> None:
    img_dir = root / "images"
    lbl_dir = root / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    tf = from_origin(0, 0, 10, 10)
    rng = np.random.default_rng(123)

    for i in range(count):
        arr = rng.uniform(0.02, 0.8, size=(13, 509, 509)).astype(np.float32)
        lbl = rng.integers(0, 4, size=(509, 509), dtype=np.uint8)
        with rasterio.open(
            img_dir / f"roi_{i:03d}.tif",
            "w",
            driver="GTiff",
            height=509,
            width=509,
            count=13,
            dtype="float32",
            transform=tf,
        ) as dst:
            dst.write(arr)
        with rasterio.open(
            lbl_dir / f"roi_{i:03d}.tif",
            "w",
            driver="GTiff",
            height=509,
            width=509,
            count=1,
            dtype="uint8",
            transform=tf,
        ) as dst:
            dst.write(lbl, 1)


def test_training_pipeline_end_to_end(tmp_path: Path):
    _write_dummy_cloudsen12(tmp_path, count=4)
    pairs = discover_cloudsen12_pairs(tmp_path)
    assert len(pairs) == 4

    ds = CloudSEN12Dataset(pairs, patch_size=256, augment=True)
    loader = DataLoader(ds, batch_size=2, shuffle=True)

    device = torch.device("cpu")
    model = build_model(encoder_weights=None).to(device)
    criterion = CombinedFocalDiceLoss(num_classes=4, gamma=2.0, alpha=0.25, lambda_dice=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    tr_loss = train_one_epoch(model, loader, optimizer, criterion, scaler, device, use_amp=False)
    va_loss, metrics = evaluate(model, loader, criterion, device, use_amp=False)

    assert tr_loss > 0.0
    assert va_loss > 0.0
    assert 0.0 <= metrics["mIoU"] <= 100.0
    assert 0.0 <= metrics["OA_det"] <= 100.0

    meter = SegmentationMeter(num_classes=4)
    meter.update(np.array([[0, 1], [2, 3]]), np.array([[0, 1], [2, 3]]))
    perfect = meter.compute()
    assert round(perfect["mIoU"], 2) == 100.0
    assert round(perfect["OA_det"], 2) == 100.0
