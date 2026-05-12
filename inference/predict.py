"""
Slice-by-slice inference → 3D volume reconstruction + TTA.

Iterates over all 155 axial slices, collects per-slice sigmoid
probability maps, stacks them into a 240×240×155 volume, and
optionally applies Test-Time Augmentation (horizontal flip averaging).

Reference: Project proposal Sections 5.6, 6.1.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.cuda.amp import autocast


@torch.no_grad()
def predict_slice(model, image_tensor, device="cuda", use_amp=True):
    """
    Predict a single slice.

    Args:
        model:        trained MedNeXt2D model.
        image_tensor: (C, H, W) input tensor.
        device:       torch device.
        use_amp:      enable BF16 mixed precision.

    Returns:
        (n_classes, H, W) sigmoid probability map.
    """
    model.eval()
    x = image_tensor.unsqueeze(0).to(device)  # (1, C, H, W)

    with autocast(enabled=use_amp, dtype=torch.bfloat16):
        output = model(x)
        if isinstance(output, list):
            output = output[0]  # Use only full-res head

    probs = torch.sigmoid(output.float()).squeeze(0)  # (n_classes, H, W)
    return probs.cpu()


@torch.no_grad()
def predict_slice_tta(model, image_tensor, device="cuda", use_amp=True):
    """
    Predict with Test-Time Augmentation (horizontal flip averaging).

    Averages predictions from the original and horizontally flipped input.

    Args:
        model:        trained MedNeXt2D model.
        image_tensor: (C, H, W) input tensor.
        device:       torch device.
        use_amp:      enable BF16 mixed precision.

    Returns:
        (n_classes, H, W) averaged sigmoid probability map.
    """
    # Original prediction
    probs_orig = predict_slice(model, image_tensor, device, use_amp)

    # Flipped prediction
    flipped = torch.flip(image_tensor, [-1])  # Horizontal flip
    probs_flip = predict_slice(model, flipped, device, use_amp)
    probs_flip = torch.flip(probs_flip, [-1])  # Flip back

    return (probs_orig + probs_flip) / 2.0


def predict_volume(model, dataset, volume_id, device="cuda",
                   use_amp=True, use_tta=False, threshold=0.5):
    """
    Predict all slices of a volume and reconstruct a 3D binary mask.

    Args:
        model:     trained MedNeXt2D model.
        dataset:   BraTSDataset instance.
        volume_id: integer volume ID.
        device:    torch device.
        use_amp:   enable BF16 mixed precision.
        use_tta:   apply test-time augmentation.
        threshold: sigmoid threshold for binarization.

    Returns:
        prob_volume:   (n_classes, H, W, D) float probability volume.
        binary_volume: (n_classes, H, W, D) binary prediction volume.
        gt_volume:     (n_classes, H, W, D) ground truth volume (if available).
    """
    model.eval()

    # Find all slices for this volume
    vol_indices = [
        i for i, (vid, _) in enumerate(dataset.samples)
        if vid == volume_id
    ]
    vol_indices.sort(key=lambda i: dataset.samples[i][1])  # Sort by z

    n_slices = len(vol_indices)
    if n_slices == 0:
        raise ValueError(f"No slices found for volume {volume_id}")

    # Get spatial dims from first slice
    sample = dataset[vol_indices[0]]
    n_classes, H, W = sample["mask"].shape

    # Allocate output volumes
    prob_volume = np.zeros((n_classes, H, W, n_slices), dtype=np.float32)
    gt_volume = np.zeros((n_classes, H, W, n_slices), dtype=np.float32)

    # Predict each slice
    predict_fn = predict_slice_tta if use_tta else predict_slice

    for z_idx, dataset_idx in enumerate(vol_indices):
        sample = dataset[dataset_idx]
        image = sample["image"]   # (C, H, W)
        mask = sample["mask"]     # (n_classes, H, W)

        probs = predict_fn(model, image, device, use_amp)
        prob_volume[:, :, :, z_idx] = probs.numpy()
        gt_volume[:, :, :, z_idx] = mask.numpy()

    # Binarize
    binary_volume = (prob_volume >= threshold).astype(np.uint8)

    return prob_volume, binary_volume, gt_volume
