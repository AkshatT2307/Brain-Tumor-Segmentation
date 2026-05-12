"""
Adaptive Frequency-Domain Boundary Supervision (AFDBS) for Phase 3.

Decomposes predicted and GT masks via 2D FFT and supervises the
high-frequency (boundary-encoding) residual with a learnable threshold α.

Steps:
  1. FFT decomposition of predicted sigmoid mask P and GT mask G.
  2. Adaptive high-pass filter H_α retaining frequencies above threshold α.
  3. Loss = ||FFT(P) ∘ H_α − FFT(G) ∘ H_α||²

α ∈ (0,1) is a learned scalar initialized at 0.3, updated by backpropagation.

Reference: Project proposal Section 5.4.
"""

import torch
import torch.nn as nn
import math


class AdaptiveHighPassFilter(nn.Module):
    """
    Differentiable adaptive high-pass filter in the frequency domain.

    Creates a smooth high-pass mask based on a learnable threshold α.
    Uses a sigmoid transition (not hard cutoff) for differentiability.

    The filter retains frequencies with normalized spatial frequency > α.

    Args:
        init_alpha: initial threshold value (default 0.3).
        sharpness:  controls how sharp the transition is (higher = sharper).
    """

    def __init__(self, init_alpha=0.3, sharpness=10.0):
        super().__init__()
        # Store α in logit space for unconstrained optimization
        init_logit = math.log(init_alpha / (1 - init_alpha))
        self.alpha_logit = nn.Parameter(torch.tensor(init_logit))
        self.sharpness = sharpness

    @property
    def alpha(self):
        """Current threshold value in (0, 1)."""
        return torch.sigmoid(self.alpha_logit)

    def forward(self, h, w):
        """
        Generate a high-pass filter mask of shape (h, w).

        Args:
            h, w: spatial dimensions of the frequency domain.

        Returns:
            (h, w) tensor with values in [0, 1], where 1 = keep.
        """
        alpha = self.alpha

        # Normalized frequency grid: center = 0, corners = sqrt(2)/2
        freq_y = torch.fft.fftfreq(h, device=self.alpha_logit.device)
        freq_x = torch.fft.fftfreq(w, device=self.alpha_logit.device)
        fy, fx = torch.meshgrid(freq_y, freq_x, indexing="ij")

        # Normalized radial frequency: 0 at DC, max ~0.707 at corners
        freq_radius = torch.sqrt(fy ** 2 + fx ** 2)
        # Scale so max is 1
        freq_radius = freq_radius / (freq_radius.max() + 1e-8)

        # Smooth high-pass: sigmoid transition around α
        mask = torch.sigmoid(self.sharpness * (freq_radius - alpha))

        return mask


class AFDBSLoss(nn.Module):
    """
    Adaptive Frequency-Domain Boundary Supervision.

    L_AFDBS = ||FFT(P) ∘ H_α − FFT(G) ∘ H_α||²

    Where H_α is a learnable high-pass filter and P, G are the predicted
    and ground truth masks respectively.

    Args:
        init_alpha: initial frequency threshold (default 0.3).
        sharpness:  sigmoid transition sharpness (default 10.0).
        per_channel: if True, use separate α per output channel.
        n_channels:  number of output channels (used if per_channel=True).
    """

    def __init__(self, init_alpha=0.3, sharpness=10.0,
                 per_channel=False, n_channels=3):
        super().__init__()
        self.per_channel = per_channel

        if per_channel:
            self.filters = nn.ModuleList([
                AdaptiveHighPassFilter(init_alpha, sharpness)
                for _ in range(n_channels)
            ])
        else:
            self.hp_filter = AdaptiveHighPassFilter(init_alpha, sharpness)

    def get_alphas(self):
        """Return current α value(s) for logging."""
        if self.per_channel:
            return [f.alpha.item() for f in self.filters]
        return [self.hp_filter.alpha.item()]

    def forward(self, logits, target):
        """
        Args:
            logits: (B, C, H, W) raw network output.
            target: (B, C, H, W) binary ground truth.

        Returns:
            Scalar AFDBS loss.
        """
        probs = torch.sigmoid(logits)
        B, C, H, W = probs.shape

        total_loss = 0.0

        for c in range(C):
            pred_c = probs[:, c]    # (B, H, W)
            gt_c = target[:, c]     # (B, H, W)

            # 2D FFT
            fft_pred = torch.fft.fft2(pred_c)
            fft_gt = torch.fft.fft2(gt_c)

            # Get high-pass filter
            if self.per_channel:
                hp_mask = self.filters[c](H, W)  # (H, W)
            else:
                hp_mask = self.hp_filter(H, W)    # (H, W)

            # Apply filter
            fft_pred_hp = fft_pred * hp_mask.unsqueeze(0)  # (B, H, W)
            fft_gt_hp = fft_gt * hp_mask.unsqueeze(0)

            # L2 loss in frequency domain
            diff = fft_pred_hp - fft_gt_hp
            loss_c = (diff.abs() ** 2).mean()
            total_loss += loss_c

        return total_loss / C
