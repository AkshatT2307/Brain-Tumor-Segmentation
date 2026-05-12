"""
3-phase loss curriculum scheduler.

Phase 1 (epochs 1-40):  Dice + Focal + deep supervision (0.5×)
Phase 2 (epochs 41-60): Dice + Boundary + deep supervision (0.5×)
Phase 3 (epochs 61-70): Dice + AFDBS + deep supervision (0.5×)

Reference: Project proposal Section 5.3.
"""

import torch.nn as nn
from losses.dice_focal import SoftDiceLoss, BinaryFocalLoss
from losses.boundary import BoundaryLoss
from losses.fdbs import AFDBSLoss


class CurriculumLoss(nn.Module):
    """
    Phase-aware composite loss for the 3-phase training curriculum.

    Automatically selects the correct loss combination based on the
    current training phase. The Dice component is always active.

    Args:
        phase_epochs:    tuple of (phase1_end, phase2_end).
        dice_kwargs:     kwargs for SoftDiceLoss.
        focal_kwargs:    kwargs for BinaryFocalLoss.
        boundary_kwargs: kwargs for BoundaryLoss.
        fdbs_kwargs:     kwargs for AFDBSLoss.
        dice_weight:     weight for Dice component (all phases).
        aux_weight:      weight for the phase-specific auxiliary loss.
    """

    def __init__(self, phase_epochs=(40, 60),
                 dice_kwargs=None, focal_kwargs=None,
                 boundary_kwargs=None, fdbs_kwargs=None,
                 dice_weight=1.0, aux_weight=1.0):
        super().__init__()

        self.phase_epochs = phase_epochs
        self.dice_weight = dice_weight
        self.aux_weight = aux_weight

        # Always-on Dice
        self.dice = SoftDiceLoss(**(dice_kwargs or {}))

        # Phase 1: Focal
        self.focal = BinaryFocalLoss(**(focal_kwargs or {}))

        # Phase 2: Boundary
        self.boundary = BoundaryLoss(**(boundary_kwargs or {}))

        # Phase 3: AFDBS
        self.afdbs = AFDBSLoss(**(fdbs_kwargs or {}))

        self._current_phase = 1

    def get_phase(self, epoch):
        """Determine current phase from epoch number."""
        if epoch < self.phase_epochs[0]:
            return 1
        elif epoch < self.phase_epochs[1]:
            return 2
        else:
            return 3

    def set_phase(self, epoch):
        """Update internal phase tracker."""
        self._current_phase = self.get_phase(epoch)

    @property
    def current_phase(self):
        return self._current_phase

    def forward(self, logits, target, epoch=None):
        """
        Compute the phase-appropriate composite loss.

        Args:
            logits: (B, C, H, W) raw network output.
            target: (B, C, H, W) binary ground truth.
            epoch:  current epoch (updates phase if provided).

        Returns:
            dict with 'total' loss and individual component values.
        """
        if epoch is not None:
            self.set_phase(epoch)

        phase = self._current_phase

        # Dice is always computed
        dice_loss = self.dice(logits, target)

        losses = {"dice": dice_loss.item()}

        if phase == 1:
            focal_loss = self.focal(logits, target)
            total = self.dice_weight * dice_loss + self.aux_weight * focal_loss
            losses["focal"] = focal_loss.item()

        elif phase == 2:
            boundary_loss = self.boundary(logits, target)
            total = self.dice_weight * dice_loss + self.aux_weight * boundary_loss
            losses["boundary"] = boundary_loss.item()

        elif phase == 3:
            afdbs_loss = self.afdbs(logits, target)
            total = self.dice_weight * dice_loss + self.aux_weight * afdbs_loss
            losses["afdbs"] = afdbs_loss.item()
            losses["alpha"] = self.afdbs.get_alphas()

        losses["total"] = total.item()
        losses["phase"] = phase

        return total, losses

    def get_afdbs_alphas(self):
        """Return current AFDBS α values for logging."""
        return self.afdbs.get_alphas()
