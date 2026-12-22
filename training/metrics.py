from __future__ import annotations

import numpy as np


class SegmentationMeter:
    """Confusion-matrix accumulator for mIoU, OA_det, Precision, Recall, and F1-Score."""

    def __init__(self, num_classes: int = 4) -> None:
        self.num_classes = num_classes
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, preds: np.ndarray, targets: np.ndarray) -> None:
        p = preds.ravel()
        t = targets.ravel()
        valid = (t >= 0) & (t < self.num_classes) & (p >= 0) & (p < self.num_classes)
        idx = t[valid] * self.num_classes + p[valid]
        self.cm += np.bincount(idx, minlength=self.num_classes**2).reshape(
            self.num_classes, self.num_classes
        )

    def compute(self) -> dict[str, float | list[float]]:
        tp = np.diag(self.cm).astype(np.float64)
        fp = self.cm.sum(axis=0).astype(np.float64) - tp
        fn = self.cm.sum(axis=1).astype(np.float64) - tp

        eps = 1e-8
        iou = tp / (tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = (2.0 * precision * recall) / (precision + recall + eps)

        total = float(self.cm.sum())
        oa_det = (tp.sum() / (total + eps)) * 100.0

        return {
            "mIoU": float(iou.mean() * 100.0),
            "OA_det": float(oa_det),
            "macro_precision": float(precision.mean() * 100.0),
            "macro_recall": float(recall.mean() * 100.0),
            "macro_f1": float(f1.mean() * 100.0),
            "per_class_iou": [round(float(x * 100.0), 2) for x in iou],
            "per_class_f1": [round(float(x * 100.0), 2) for x in f1],
        }
