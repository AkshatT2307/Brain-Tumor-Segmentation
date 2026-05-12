"""
Distance-transform boundary loss for Phase 2 of the curriculum.

Penalizes predictions proportionally to their distance from the true
boundary surface. Uses scipy EDT to compute distance maps from GT masks.

Reference: Kervadec et al., "Boundary loss for highly unbalanced
segmentation", MIDL 2019.
"""

import torch
import torch.nn as nn
import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_distance_map(mask_np):
    """
    Compute a signed distance map from a binary mask.

    Positive values = inside the region (distance to boundary).
    Negative values = outside the region.

    Args:
        mask_np: (H, W) binary numpy array.

    Returns:
        (H, W) float32 signed distance map, normalized to [-1, 1].
    """
    if mask_np.sum() == 0:
        return np.zeros_like(mask_np, dtype=np.float32)
    if mask_np.sum() == mask_np.size:
        return np.ones_like(mask_np, dtype=np.float32)

    # Distance from foreground boundary (inside)
    dist_inside = distance_transform_edt(mask_np)
    # Distance from background boundary (outside)
    dist_outside = distance_transform_edt(1 - mask_np)

    # Signed distance: positive inside, negative outside
    signed_dist = dist_inside - dist_outside

    # Normalize to [-1, 1]
    max_abs = np.abs(signed_dist).max()
    if max_abs > 0:
        signed_dist = signed_dist / max_abs

    return signed_dist.astype(np.float32)


def compute_distance_maps_batch(target):
    """
    Compute distance maps for an entire batch of binary masks.

    Args:
        target: (B, C, H, W) binary tensor.

    Returns:
        (B, C, H, W) distance map tensor on the same device as target.
    """
    B, C, H, W = target.shape
    dist_maps = np.zeros((B, C, H, W), dtype=np.float32)

    target_np = target.detach().cpu().numpy()
    for b in range(B):
        for c in range(C):
            dist_maps[b, c] = compute_distance_map(target_np[b, c])

    return torch.from_numpy(dist_maps).to(target.device)


class BoundaryLoss(nn.Module):
    """
    Boundary loss using distance transform weighting.

    L_boundary = mean( sigmoid(logits) * dist_map )

    Where dist_map is the signed distance transform of the GT mask.
    The loss encourages predictions to align with the GT boundary by
    penalizing confident predictions far from the boundary more heavily.

    Args:
        include_background: if True, compute loss for all channels.
    """

    def __init__(self, include_background=True):
        super().__init__()
        self.include_background = include_background

    def forward(self, logits, target):
        """
        Args:
            logits: (B, C, H, W) raw network output.
            target: (B, C, H, W) binary ground truth.

        Returns:
            Scalar boundary loss.
        """
        probs = torch.sigmoid(logits)

        # Compute distance maps (scipy, on CPU then back to GPU)
        dist_maps = compute_distance_maps_batch(target)

        if not self.include_background:
            probs = probs[:, 1:]
            dist_maps = dist_maps[:, 1:]

        # Boundary loss: inner product of predicted probabilities
        # with distance map. Predictions matching GT have low loss.
        loss = (probs * dist_maps).mean()
        return loss
