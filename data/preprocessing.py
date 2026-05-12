"""
CLAHE slice-by-slice function, z-score normalization over brain mask,
brain mask generation from raw volumes. This is the pipeline from raw
.nii.gz to model-ready tensors.

Supports two data backends:
  1. Raw NIfTI (.nii.gz) volumes  →  full pipeline: brain mask → z-score → CLAHE
  2. Pre-sliced h5 files          →  already z-score normalised, only CLAHE applied
"""

import numpy as np
import cv2


# ── Brain mask generation ────────────────────────────────────────────────

def generate_brain_mask(volume: np.ndarray, threshold: float = 0.0,
                        collapse_last: bool = True) -> np.ndarray:
    """
    Create a binary brain mask from raw intensity data.

    Non-brain voxels in BraTS are exactly zero. When multiple modalities
    are present (last axis), the union across modalities is taken.

    Handles:
        (H, W)       → (H, W)        single 2D slice, single modality
        (H, W, M)    → (H, W)        single 2D slice, M modalities
        (H, W, D)    → (H, W, D)     3D volume, single modality
        (H, W, D, M) → (H, W, D)     3D volume, M modalities

    Args:
        volume: input array of any supported shape.
        threshold: intensity threshold for foreground detection.
        collapse_last: if True, treat the last axis as modalities and
                       collapse it via logical-or.  Default True.

    Returns:
        Binary mask with dtype bool, one dimension fewer if collapsed.
    """
    if volume.ndim >= 3 and collapse_last:
        mask = np.any(np.abs(volume) > threshold, axis=-1)
    else:
        mask = np.abs(volume) > threshold
    return mask.astype(bool)


# ── Z-score normalization ────────────────────────────────────────────────

def zscore_normalize(volume: np.ndarray,
                     mask: np.ndarray | None = None) -> np.ndarray:
    """
    Per-modality z-score normalization computed ONLY over the brain mask.

    For each modality channel the mean and std are computed from the
    masked region; voxels outside the mask are left at zero.

    Args:
        volume: (H, W, D, M) raw intensity volume.
        mask:   (H, W, D) bool brain mask.  If None, one is generated.

    Returns:
        Normalised volume with the same shape.
    """
    if mask is None:
        mask = generate_brain_mask(volume)

    out = np.zeros_like(volume, dtype=np.float32)
    n_mods = volume.shape[-1]

    for m in range(n_mods):
        ch = volume[..., m]
        brain_vals = ch[mask]

        if brain_vals.size == 0:
            continue

        mu  = brain_vals.mean()
        std = brain_vals.std()

        if std < 1e-8:
            std = 1.0

        normalised = (ch - mu) / std
        normalised[~mask] = 0.0
        out[..., m] = normalised

    return out


# ── CLAHE (Contrast Limited Adaptive Histogram Equalisation) ─────────────

def apply_clahe_slice(slice_2d: np.ndarray,
                      clip_limit: float = 2.0,
                      tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE to a single 2D grayscale slice.

    The input is expected to be a float array (any range).  It is rescaled
    to uint8 for OpenCV's CLAHE, then mapped back to float32 [0, 1].

    Args:
        slice_2d:       (H, W) float array.
        clip_limit:     CLAHE clip limit.
        tile_grid_size: tile grid for CLAHE.

    Returns:
        (H, W) float32 array in [0, 1].
    """
    vmin, vmax = slice_2d.min(), slice_2d.max()
    if vmax - vmin < 1e-8:
        return np.zeros_like(slice_2d, dtype=np.float32)

    scaled = ((slice_2d - vmin) / (vmax - vmin) * 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced = clahe.apply(scaled)

    return enhanced.astype(np.float32) / 255.0


def apply_clahe_volume(volume: np.ndarray,
                       clip_limit: float = 2.0,
                       tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE slice-by-slice to every modality of a 3D (or 4D) volume.

    If the input is (H, W, M) — a single axial slice with M modalities —
    CLAHE is applied per-modality.  If (H, W, D, M) — full volume — it is
    applied slice-by-slice along the depth axis for each modality.

    Returns:
        Volume with the same shape, float32 in [0, 1] per slice.
    """
    out = np.zeros_like(volume, dtype=np.float32)

    if volume.ndim == 3:
        # (H, W, M)
        for m in range(volume.shape[-1]):
            out[:, :, m] = apply_clahe_slice(volume[:, :, m],
                                             clip_limit, tile_grid_size)
    elif volume.ndim == 4:
        # (H, W, D, M)
        for d in range(volume.shape[2]):
            for m in range(volume.shape[3]):
                out[:, :, d, m] = apply_clahe_slice(volume[:, :, d, m],
                                                    clip_limit, tile_grid_size)
    else:
        raise ValueError(f"Expected 3D or 4D volume, got {volume.ndim}D")

    return out


# ── Full preprocessing pipeline ──────────────────────────────────────────

def preprocess_slice(image: np.ndarray,
                     apply_clahe: bool = True,
                     clip_limit: float = 2.0) -> np.ndarray:
    """
    Preprocess a single slice that is already z-score normalised (h5 data).

    Steps:
        1. Optionally apply CLAHE per-modality for contrast enhancement.
        2. Convert to float32.

    Args:
        image:       (H, W, M) float array — already normalised.
        apply_clahe: whether to apply CLAHE contrast enhancement.
        clip_limit:  CLAHE clip limit.

    Returns:
        (H, W, M) float32 array.
    """
    image = image.astype(np.float32)

    if apply_clahe:
        image = apply_clahe_volume(image, clip_limit=clip_limit)

    return image


def preprocess_volume_raw(volume: np.ndarray,
                          apply_clahe: bool = True,
                          clip_limit: float = 2.0) -> np.ndarray:
    """
    Full pipeline for a raw NIfTI volume (not yet normalised).

    Steps:
        1. Generate brain mask from raw intensities.
        2. Z-score normalise each modality over the brain mask.
        3. Optionally apply CLAHE slice-by-slice.

    Args:
        volume:      (H, W, D, M) raw intensity volume.
        apply_clahe: whether to apply CLAHE.
        clip_limit:  CLAHE clip limit.

    Returns:
        (H, W, D, M) float32 preprocessed volume.
    """
    mask   = generate_brain_mask(volume)
    normed = zscore_normalize(volume, mask)

    if apply_clahe:
        normed = apply_clahe_volume(normed, clip_limit=clip_limit)

    return normed
