"""
Auxiliary segmentation heads attached to each decoder stage. During training
all heads contribute to the loss; at inference only the final head is used.

The deep supervision heads are already built into MedNeXt2D when
deep_supervision=True. This module provides the loss weighting logic.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepSupervisionWrapper(nn.Module):
    """
    Wraps a model that returns [full_res, ds1, ds2, ds3, ds4] when
    deep_supervision=True and applies exponentially decaying weights
    to auxiliary losses.

    Args:
        model:   MedNeXt2D instance with deep_supervision=True
        weights: list of 5 floats for [out_0, out_1, out_2, out_3, out_4]
                 defaults to [1.0, 0.5, 0.25, 0.125, 0.0625]
    """

    def __init__(self, model, weights=None):
        super().__init__()
        self.model = model

        if weights is None:
            weights = [1.0, 0.5, 0.25, 0.125, 0.0625]
        total = sum(weights)
        self.weights = [w / total for w in weights]

    def forward(self, x):
        return self.model(x)

    def compute_loss(self, outputs, target, loss_fn):
        """
        Compute weighted sum of losses across all decoder stages.

        Args:
            outputs: list of [out_0, out_1, ..., out_4] from model
            target:  ground truth mask (B, C, H, W)
            loss_fn: callable loss function(pred, target) -> scalar

        Returns:
            Weighted total loss.
        """
        if not isinstance(outputs, list):
            return loss_fn(outputs, target)

        total_loss = 0.0
        for i, (out, w) in enumerate(zip(outputs, self.weights)):
            if out.shape[-2:] != target.shape[-2:]:
                out = F.interpolate(
                    out, size=target.shape[-2:],
                    mode="bilinear", align_corners=False,
                )
            total_loss += w * loss_fn(out, target)

        return total_loss
