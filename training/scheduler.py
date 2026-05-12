"""
Learning rate scheduler and phase-transition logic.

Poly LR decay adapted from MedNeXt (nnunet_mednext/training/learning_rate/poly_lr.py),
extended with linear warmup and curriculum phase awareness.
"""

import math
from torch.optim.lr_scheduler import LambdaLR


# ── Poly LR (from MedNeXt) ──────────────────────────────────────────────

def poly_lr(epoch, max_epochs, initial_lr, exponent=0.9):
    """
    Polynomial learning rate decay — directly from MedNeXt.

    lr = initial_lr * (1 - epoch / max_epochs) ^ exponent
    """
    return initial_lr * (1 - epoch / max_epochs) ** exponent


# ── Poly LR with Warmup ─────────────────────────────────────────────────

class PolyLRWithWarmup:
    """
    Combines linear warmup with polynomial decay.

    For the first `warmup_epochs`, LR linearly increases from 0 to
    initial_lr. After that, standard poly decay is applied over the
    remaining epochs.

    Args:
        optimizer:     PyTorch optimizer.
        max_epochs:    total number of training epochs.
        warmup_epochs: number of warmup epochs.
        exponent:      polynomial exponent (default 0.9 per nnU-Net/MedNeXt).
        initial_lr:    base learning rate.
    """

    def __init__(self, optimizer, max_epochs, warmup_epochs=10,
                 exponent=0.9, initial_lr=1e-3):
        self.optimizer = optimizer
        self.max_epochs = max_epochs
        self.warmup_epochs = warmup_epochs
        self.exponent = exponent
        self.initial_lr = initial_lr

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                # Linear warmup: 0 → 1
                return (epoch + 1) / warmup_epochs
            else:
                # Poly decay over remaining epochs
                decay_epoch = epoch - warmup_epochs
                decay_total = max_epochs - warmup_epochs
                return (1 - decay_epoch / decay_total) ** exponent

        self.scheduler = LambdaLR(optimizer, lr_lambda)

    def step(self, epoch=None):
        self.scheduler.step(epoch)

    def get_last_lr(self):
        return self.scheduler.get_last_lr()


# ── Cosine Annealing with Warmup ─────────────────────────────────────────

class CosineAnnealingWithWarmup:
    """
    Cosine annealing schedule with linear warmup.

    Args:
        optimizer:     PyTorch optimizer.
        max_epochs:    total number of training epochs.
        warmup_epochs: number of warmup epochs.
        eta_min:       minimum learning rate at the end of cosine decay.
    """

    def __init__(self, optimizer, max_epochs, warmup_epochs=10, eta_min=1e-6):
        self.optimizer = optimizer
        self.max_epochs = max_epochs
        self.warmup_epochs = warmup_epochs
        self.eta_min = eta_min

        # Read initial LR from optimizer
        self.base_lr = optimizer.param_groups[0]["lr"]

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            else:
                progress = (epoch - warmup_epochs) / (max_epochs - warmup_epochs)
                cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
                min_ratio = eta_min / self.base_lr
                return min_ratio + (1 - min_ratio) * cosine_decay

        self.scheduler = LambdaLR(optimizer, lr_lambda)

    def step(self, epoch=None):
        self.scheduler.step(epoch)

    def get_last_lr(self):
        return self.scheduler.get_last_lr()


# ── Phase Transition Manager ────────────────────────────────────────────

class PhaseManager:
    """
    Manages the 3-phase curriculum transition.

    Phase 1: Dice + Focal only
    Phase 2: + Boundary loss
    Phase 3: + FDBS loss

    Args:
        phase_epochs: tuple of (phase1_end, phase2_end).
                      Phase 3 runs until max_epochs.
                      Example: (100, 200) for a 300-epoch run.
    """

    def __init__(self, phase_epochs=(100, 200)):
        self.phase_epochs = phase_epochs

    def get_phase(self, epoch):
        """Returns current phase (1, 2, or 3) based on epoch."""
        if epoch < self.phase_epochs[0]:
            return 1
        elif epoch < self.phase_epochs[1]:
            return 2
        else:
            return 3

    def phase_changed(self, epoch):
        """Returns True if this epoch is the first epoch of a new phase."""
        return epoch in self.phase_epochs
