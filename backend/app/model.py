from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from .config import CHECKPOINTS_DIR


class ModelNotReadyError(RuntimeError):
    """Raised when U-Net inference is requested while no valid checkpoint is loaded."""


def normalize_sentinel2(image_chw: np.ndarray) -> np.ndarray:
    """Normalize Sentinel-2 13-band array to surface reflectance float32 in [0.0, 1.5]."""
    arr = image_chw.astype(np.float32, copy=False)
    if arr.size > 0 and float(np.nanmax(arr)) > 2.0:
        arr = arr / 10000.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.5, neginf=0.0)
    return np.clip(arr, 0.0, 1.5).astype(np.float32)


class CloudSegmentationService:
    """Manages backend-resident Hybrid U-Net ResNet-34 (13-band -> 4-class CloudSEN12)."""

    def __init__(self, checkpoints_dir: Path = CHECKPOINTS_DIR) -> None:
        self.checkpoints_dir = checkpoints_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=13,
            classes=4,
        ).to(self.device)
        self.model.eval()

        self.state: str = "missing"  # "ready" | "missing" | "error"
        self.checkpoint_name: str | None = None
        self.error_message: str | None = None

        self.auto_load_from_storage()

    def _find_checkpoint(self) -> Path | None:
        env_path = os.environ.get("MODEL_CHECKPOINT_PATH")
        if env_path:
            p = Path(env_path)
            if p.is_file():
                return p
            raise FileNotFoundError(f"MODEL_CHECKPOINT_PATH tidak ditemukan: {env_path}")

        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        preferred = self.checkpoints_dir / "best_unet_resnet34_cloudsen12.pth"
        if preferred.is_file():
            return preferred

        candidates = sorted(
            [p for p in self.checkpoints_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pth", ".pt"}],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return candidates[0] if candidates else None

    def auto_load_from_storage(self) -> dict[str, Any]:
        """Automatically discover and load U-Net checkpoint from backend/storage/checkpoints/."""
        self.state = "missing"
        self.checkpoint_name = None
        self.error_message = None

        try:
            ckpt = self._find_checkpoint()
        except Exception as exc:
            self.state = "error"
            self.error_message = str(exc)
            return self.status()

        if ckpt is None:
            self.state = "missing"
            self.error_message = (
                "File model belum ditemukan di backend/storage/checkpoints/ "
                "(diharapkan best_unet_resnet34_cloudsen12.pth). "
                "Jalankan skrip training CloudSEN12 terlebih dahulu."
            )
            return self.status()

        try:
            self.load_checkpoint(ckpt)
        except Exception as exc:
            self.state = "error"
            self.checkpoint_name = ckpt.name
            self.error_message = f"Gagal memuat checkpoint '{ckpt.name}': {exc}"
        return self.status()

    def load_checkpoint(self, checkpoint_path: Path) -> dict[str, Any]:
        """Load a trained PyTorch state_dict (.pt/.pth) into Hybrid U-Net ResNet-34."""
        payload = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if isinstance(payload, dict):
            for key in ("model_state_dict", "state_dict", "model"):
                if key in payload and isinstance(payload[key], dict):
                    payload = payload[key]
                    break

        if not isinstance(payload, dict):
            raise ValueError("Format checkpoint tidak valid: state_dict tidak ditemukan.")

        cleaned_state: dict[str, Any] = {}
        for k, v in payload.items():
            name = k
            for prefix in ("module.", "model."):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
            cleaned_state[name] = v

        self.model.load_state_dict(cleaned_state, strict=True)
        self.model.eval()
        self.state = "ready"
        self.checkpoint_name = checkpoint_path.name
        self.error_message = None
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "architecture": "Hybrid U-Net ResNet-34",
            "in_channels": 13,
            "num_classes": 4,
            "device": str(self.device),
            "ready": self.state == "ready",
            "state": self.state,
            "checkpoint_name": self.checkpoint_name,
            "checkpoints_dir": str(self.checkpoints_dir),
            "error": self.error_message,
        }

    def predict(self, image_chw: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Run 4-class cloud segmentation using the backend Hybrid U-Net ResNet-34."""
        if self.state != "ready":
            raise ModelNotReadyError(
                self.error_message or "Model Hybrid U-Net ResNet-34 belum siap di backend."
            )
        if image_chw.shape[0] != 13:
            raise ValueError(f"Input harus 13 kanal Sentinel-2, diterima {image_chw.shape[0]} kanal.")

        norm = normalize_sentinel2(image_chw)
        valid_mask = np.any(norm > 1e-6, axis=0)
        mask, mean_conf = self._predict_unet_tiled(norm)
        # Preserve NoData border pixels as Clear Sky (0) rather than hallucinating cloud/shadow
        mask[~valid_mask] = 0

        return mask.astype(np.uint8), {
            "mode": "unet_resnet34",
            "mean_confidence": round(float(mean_conf), 4),
            "checkpoint_name": self.checkpoint_name,
        }

    @torch.inference_mode()
    def _predict_unet_tiled(
        self,
        norm_chw: np.ndarray,
        patch_size: int = 256,
        stride: int = 192,
    ) -> tuple[np.ndarray, float]:
        """Sliding-window inference supporting 256x256, 509x509, and larger GeoTIFF scenes."""
        _, h, w = norm_chw.shape
        pad_h = max(0, patch_size - h)
        pad_w = max(0, patch_size - w)
        if pad_h > 0 or pad_w > 0:
            padded = np.pad(norm_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        else:
            padded = norm_chw

        _, hp, wp = padded.shape
        ys = list(range(0, max(1, hp - patch_size + 1), stride))
        if ys[-1] + patch_size < hp:
            ys.append(hp - patch_size)
        xs = list(range(0, max(1, wp - patch_size + 1), stride))
        if xs[-1] + patch_size < wp:
            xs.append(wp - patch_size)

        prob_acc = np.zeros((4, hp, wp), dtype=np.float32)
        count_acc = np.zeros((1, hp, wp), dtype=np.float32)

        for y in ys:
            for x in xs:
                tile = padded[:, y : y + patch_size, x : x + patch_size]
                tensor = torch.from_numpy(tile).unsqueeze(0).to(self.device)
                logits = self.model(tensor)
                probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                prob_acc[:, y : y + patch_size, x : x + patch_size] += probs
                count_acc[:, y : y + patch_size, x : x + patch_size] += 1.0

        avg_probs = prob_acc[:, :h, :w] / np.maximum(count_acc[:, :h, :w], 1.0)
        mask = np.argmax(avg_probs, axis=0).astype(np.uint8)
        mean_conf = float(np.mean(np.max(avg_probs, axis=0)))
        return mask, mean_conf
