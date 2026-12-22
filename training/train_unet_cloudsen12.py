from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from dataset import CloudSEN12Dataset, discover_cloudsen12_pairs
from losses import CombinedFocalDiceLoss
from metrics import SegmentationMeter


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(encoder_weights: str | None = "imagenet") -> torch.nn.Module:
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights=encoder_weights,
        in_channels=13,
        classes=4,
    )


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.item()) * images.size(0)
    return total_loss / max(1, len(loader.dataset))


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    meter = SegmentationMeter(num_classes=4)

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)

        total_loss += float(loss.item()) * images.size(0)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        meter.update(preds, masks.cpu().numpy())

    return total_loss / max(1, len(loader.dataset)), meter.compute()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Hybrid U-Net ResNet-34 on CloudSEN12 L1C High (4 classes)"
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to CloudSEN12 L1C high dataset root")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "backend" / "storage" / "checkpoints",
        help="Directory to save best_unet_resnet34_cloudsen12.pth",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet encoder weights")
    args = parser.parse_args()

    set_seed(args.seed)
    pairs = discover_cloudsen12_pairs(args.data_dir)
    if not pairs:
        raise FileNotFoundError(
            f"Tidak ditemukan pasangan citra L1C dan label di {args.data_dir}. "
            "Pastikan struktur folder berisi images/ + labels/ atau subfolder ROI."
        )

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_split))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    train_ds = CloudSEN12Dataset(train_pairs, patch_size=args.patch_size, augment=True)
    val_ds = CloudSEN12Dataset(val_pairs, patch_size=args.patch_size, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = build_model(None if args.no_pretrained else "imatest_missing_and_corrupt_model_error_handlinggenet").to(device)
    criterion = CombinedFocalDiceLoss(num_classes=4, gamma=2.0, alpha=0.25, lambda_dice=1.0, eps=1e-6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = args.output_dir / "best_unet_resnet34_cloudsen12.pth"
    history_path = args.output_dir / "training_history.json"

    best_miou = -1.0
    history: list[dict] = []

    print(f"Training Hybrid U-Net ResNet-34 on {device} | Train: {len(train_ds)} | Val: {len(val_ds)}")
    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, use_amp)
        va_loss, metrics = evaluate(model, val_loader, criterion, device, use_amp)
        scheduler.step()

        record = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            **{k: round(v, 3) if isinstance(v, float) else v for k, v in metrics.items()},
        }
        history.append(record)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | "
            f"mIoU: {metrics['mIoU']:.2f}% | OA_det: {metrics['OA_det']:.2f}% | F1: {metrics['macro_f1']:.2f}%"
        )

        if metrics["mIoU"] > best_miou:
            best_miou = metrics["mIoU"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "metrics": metrics,
                    "classes": ["Clear Sky", "Thick Cloud", "Thin Cloud", "Cloud Shadow"],
                },
                best_ckpt,
            )

    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Selesai! Checkpoint terbaik (mIoU={best_miou:.2f}%) tersimpan di: {best_ckpt}")


if __name__ == "__main__":
    main()
