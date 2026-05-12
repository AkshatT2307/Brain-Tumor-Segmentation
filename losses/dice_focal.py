"""
Combined Dice + Focal loss for Phase 1 of the curriculum.

Dice handles global overlap and class imbalance; Focal down-weights easy
negatives and focuses on hard, misclassified foreground voxels like ET.

Uses per-channel sigmoid (not softmax) because BraTS regions (WT, TC, ET)
are overlapping binary masks.

Adapted from MedNeXt (nnunet_mednext/training/loss_functions/dice_loss.py
and focal_loss.py) — simplified for 2D sigmoid-based BraTS regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Soft Dice Loss (sigmoid) ────────────────────────────────────────────

class SoftDiceLoss(nn.Module):
    """
    Differentiable Dice loss operating on sigmoid probabilities.

    Adapted from MedNeXt's SoftDiceLoss, changed from softmax to sigmoid
    for BraTS overlapping binary regions.

    Args:
        smooth:     Laplace smoothing to prevent division by zero.
        do_bg:      if False, skip channel 0 (background) from loss.
        batch_dice: if True, compute Dice over entire batch rather than
                    per-sample.
    """

    def __init__(self, smooth=1.0, do_bg=True, batch_dice=False):
        super().__init__()
        self.smooth = smooth
        self.do_bg = do_bg
        self.batch_dice = batch_dice

    def forward(self, logits, target):
        """
        Args:
            logits: (B, C, H, W) raw network output (pre-sigmoid)
            target: (B, C, H, W) binary ground truth masks
        """
        probs = torch.sigmoid(logits)

        if self.batch_dice:
            axes = [0] + list(range(2, len(probs.shape)))
        else:
            axes = list(range(2, len(probs.shape)))

        tp = (probs * target).sum(dim=axes)
        fp = (probs * (1 - target)).sum(dim=axes)
        fn = ((1 - probs) * target).sum(dim=axes)

        dc = (2 * tp + self.smooth) / (2 * tp + fp + fn + self.smooth)

        if not self.do_bg:
            if self.batch_dice:
                dc = dc[1:]
            else:
                dc = dc[:, 1:]

        return 1.0 - dc.mean()


# ── Focal Loss (sigmoid, per-channel) ───────────────────────────────────

class BinaryFocalLoss(nn.Module):
    """
    Binary focal loss for multi-label (overlapping region) segmentation.

    Adapted from MedNeXt's FocalLoss — rewritten for per-channel sigmoid
    instead of multi-class softmax.

    Focal_Loss = -alpha * (1-p_t)^gamma * log(p_t)

    Args:
        alpha:  balancing factor for positive vs negative.
        gamma:  focusing parameter (higher = more focus on hard examples).
    """

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, target):
        """
        Args:
            logits: (B, C, H, W) raw network output
            target: (B, C, H, W) binary ground truth
        """
        probs = torch.sigmoid(logits)

        # p_t = p if y=1, (1-p) if y=0
        p_t = probs * target + (1 - probs) * (1 - target)
        # alpha_t = alpha if y=1, (1-alpha) if y=0
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)

        focal_weight = alpha_t * (1 - p_t).pow(self.gamma)

        # BCE computed from logits for numerical stability
        bce = F.binary_cross_entropy_with_logits(
            logits, target, reduction="none",
        )

        loss = focal_weight * bce
        return loss.mean()


# ── Combined Dice + Focal ───────────────────────────────────────────────

class DiceFocalLoss(nn.Module):
    """
    Phase 1 loss: weighted combination of Dice and Focal.

    L = w_dice * DiceLoss + w_focal * FocalLoss

    Adapted from MedNeXt's DC_and_BCE_loss pattern.

    Args:
        weight_dice:  weight for Dice component.
        weight_focal: weight for Focal component.
        dice_kwargs:  kwargs passed to SoftDiceLoss.
        focal_kwargs: kwargs passed to BinaryFocalLoss.
    """

    def __init__(self, weight_dice=1.0, weight_focal=1.0,
                 dice_kwargs=None, focal_kwargs=None):
        super().__init__()
        self.weight_dice = weight_dice
        self.weight_focal = weight_focal

        self.dice = SoftDiceLoss(**(dice_kwargs or {}))
        self.focal = BinaryFocalLoss(**(focal_kwargs or {}))

    def forward(self, logits, target):
        """
        Args:
            logits: (B, C, H, W) raw network output
            target: (B, C, H, W) binary ground truth
        """
        dice_loss = self.dice(logits, target)
        focal_loss = self.focal(logits, target)
        return self.weight_dice * dice_loss + self.weight_focal * focal_loss
