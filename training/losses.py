from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedFocalDiceLoss(nn.Module):
    """Combined Focal Loss + Dice Loss matching Proposal Equations (3.2)-(3.4).

    Parameters:
      gamma: focusing parameter (default 2.0)
      alpha: balancing factor (default 0.25)
      lambda_dice: weight for Dice loss (default 1.0)
      eps: numerical stability constant (default 1e-6)
    """

    def __init__(
        self,
        num_classes: int = 4,
        gamma: float = 2.0,
        alpha: float = 0.25,
        lambda_dice: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.alpha = alpha
        self.lambda_dice = lambda_dice
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1).clamp(min=self.eps, max=1.0 - self.eps)
        targets_oh = F.one_hot(targets.long(), num_classes=self.num_classes)
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()

        # Focal loss (Equation 3.3)
        focal = -self.alpha * ((1.0 - probs) ** self.gamma) * targets_oh * torch.log(probs)
        focal_loss = focal.sum(dim=1).mean()

        # Soft multi-class Dice loss (Equation 3.4)
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_oh, dim=dims)
        cardinality = torch.sum(probs + targets_oh, dim=dims)
        dice_score = (2.0 * intersection + self.eps) / (cardinality + self.eps)
        dice_loss = 1.0 - dice_score.mean()

        return focal_loss + self.lambda_dice * dice_loss
