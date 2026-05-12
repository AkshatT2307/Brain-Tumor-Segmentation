"""
Training-time augmentations for 2D BraTS slices.

Augmentation parameters adapted from MedNeXt's default_2D_augmentation_params
(nnunet_mednext/training/data_augmentation/default_data_augmentation.py),
re-implemented with torchvision and scipy to avoid the batchgenerators
dependency.

All transforms operate jointly on image (C, H, W) and mask (C, H, W)
tensors to ensure spatial consistency.
"""

import torch
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


# ── MedNeXt default 2D augmentation parameters ──────────────────────────
# Taken directly from nnunet_mednext default_2D_augmentation_params:

MEDNEXT_2D_PARAMS = {
    "do_elastic": True,
    "elastic_deform_alpha": (0.0, 200.0),
    "elastic_deform_sigma": (9.0, 13.0),
    "p_eldef": 0.2,

    "do_scaling": True,
    "scale_range": (0.85, 1.25),
    "p_scale": 0.2,

    "do_rotation": True,
    "rotation_range": (-180.0, 180.0),   # degrees, 2D: full rotation
    "p_rot": 0.2,

    "do_gamma": True,
    "gamma_range": (0.7, 1.5),
    "gamma_retain_stats": True,
    "p_gamma": 0.3,

    "do_mirror": True,
    "mirror_axes": (0, 1),  # horizontal and vertical

    "do_brightness": False,
    "brightness_mu": 0.0,
    "brightness_sigma": 0.1,
    "p_brightness": 0.15,
}


# ── Individual Transform Functions ──────────────────────────────────────

def random_mirror(image, mask, axes=(0, 1), p=0.5):
    """Random flipping along specified spatial axes."""
    for ax in axes:
        if np.random.random() < p:
            # +2 because tensors are (C, H, W) and axes refer to spatial dims
            dim = ax + 1 if image.dim() == 3 else ax
            image = torch.flip(image, [dim])
            mask = torch.flip(mask, [dim])
    return image, mask


def random_rotation(image, mask, angle_range=(-180, 180), p=0.2):
    """Random 2D rotation (same angle applied to image and mask)."""
    if np.random.random() > p:
        return image, mask

    angle = np.random.uniform(angle_range[0], angle_range[1])
    theta_rad = np.deg2rad(angle)
    cos_a, sin_a = np.cos(theta_rad), np.sin(theta_rad)

    # Affine matrix for 2D rotation (no translation)
    theta = torch.tensor([
        [cos_a, -sin_a, 0],
        [sin_a,  cos_a, 0],
    ], dtype=image.dtype).unsqueeze(0)

    # Add batch dim
    img_4d = image.unsqueeze(0)
    mask_4d = mask.unsqueeze(0)

    grid = torch.nn.functional.affine_grid(
        theta, img_4d.shape, align_corners=False,
    )
    image_rot = torch.nn.functional.grid_sample(
        img_4d, grid, mode="bilinear", padding_mode="zeros",
        align_corners=False,
    ).squeeze(0)
    mask_rot = torch.nn.functional.grid_sample(
        mask_4d, grid, mode="nearest", padding_mode="zeros",
        align_corners=False,
    ).squeeze(0)

    return image_rot, mask_rot


def random_scale(image, mask, scale_range=(0.85, 1.25), p=0.2):
    """Random isotropic scaling via affine grid."""
    if np.random.random() > p:
        return image, mask

    scale = np.random.uniform(scale_range[0], scale_range[1])

    theta = torch.tensor([
        [scale, 0, 0],
        [0, scale, 0],
    ], dtype=image.dtype).unsqueeze(0)

    img_4d = image.unsqueeze(0)
    mask_4d = mask.unsqueeze(0)

    grid = torch.nn.functional.affine_grid(
        theta, img_4d.shape, align_corners=False,
    )
    image_sc = torch.nn.functional.grid_sample(
        img_4d, grid, mode="bilinear", padding_mode="zeros",
        align_corners=False,
    ).squeeze(0)
    mask_sc = torch.nn.functional.grid_sample(
        mask_4d, grid, mode="nearest", padding_mode="zeros",
        align_corners=False,
    ).squeeze(0)

    return image_sc, mask_sc


def elastic_deformation(image, mask, alpha=(0, 200), sigma=(9, 13), p=0.2):
    """
    Random elastic deformation (adapted from MedNeXt parameters).

    Generates random displacement fields, smooths them with a Gaussian,
    then applies via interpolation.
    """
    if np.random.random() > p:
        return image, mask

    _, h, w = image.shape
    alpha_val = np.random.uniform(alpha[0], alpha[1])
    sigma_val = np.random.uniform(sigma[0], sigma[1])

    # Random displacement fields
    dx = gaussian_filter(np.random.randn(h, w) * alpha_val, sigma_val)
    dy = gaussian_filter(np.random.randn(h, w) * alpha_val, sigma_val)

    y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    coords_y = np.clip(y + dy, 0, h - 1)
    coords_x = np.clip(x + dx, 0, w - 1)

    # Apply to each channel
    img_np = image.numpy()
    mask_np = mask.numpy()

    img_out = np.zeros_like(img_np)
    mask_out = np.zeros_like(mask_np)

    for c in range(img_np.shape[0]):
        img_out[c] = map_coordinates(
            img_np[c], [coords_y, coords_x], order=3, mode="reflect",
        )
    for c in range(mask_np.shape[0]):
        mask_out[c] = map_coordinates(
            mask_np[c], [coords_y, coords_x], order=0, mode="reflect",
        )

    return torch.from_numpy(img_out), torch.from_numpy(mask_out)


def gamma_augmentation(image, gamma_range=(0.7, 1.5), retain_stats=True,
                       p=0.3):
    """
    Random gamma intensity augmentation (from MedNeXt GammaTransform).

    Per-channel: normalize to [0,1], apply gamma, rescale back.
    """
    if np.random.random() > p:
        return image

    gamma = np.random.uniform(gamma_range[0], gamma_range[1])

    result = image.clone()
    for c in range(image.shape[0]):
        ch = result[c]
        if retain_stats:
            mn, sd = ch.mean(), ch.std()

        # Normalize to [0, 1]
        ch_min, ch_max = ch.min(), ch.max()
        rng = ch_max - ch_min
        if rng > 1e-8:
            ch = (ch - ch_min) / rng
            ch = ch.pow(gamma)
            ch = ch * rng + ch_min

        if retain_stats and sd > 1e-8:
            ch = (ch - ch.mean()) / (ch.std() + 1e-8) * sd + mn

        result[c] = ch

    return result


def brightness_augmentation(image, mu=0.0, sigma=0.1, p=0.15):
    """Additive brightness noise (from MedNeXt params)."""
    if np.random.random() > p:
        return image
    offset = np.random.normal(mu, sigma)
    return image + offset


# ── Composite Transform ─────────────────────────────────────────────────

class BraTSAugmentation:
    """
    Composite augmentation pipeline for BraTS 2D slices.

    Applies augmentations in the same order as MedNeXt:
    1. Elastic deformation
    2. Rotation
    3. Scaling
    4. Gamma augmentation
    5. Mirror (flip)
    6. Brightness (optional)

    All spatial transforms are applied jointly to image and mask.

    Args:
        params: dict of augmentation parameters (defaults to MedNeXt 2D
                params if None).
        is_train: if False, no augmentations are applied (pass-through).
    """

    def __init__(self, params=None, is_train=True):
        self.params = params or MEDNEXT_2D_PARAMS
        self.is_train = is_train

    def __call__(self, image, mask):
        """
        Args:
            image: (C, H, W) tensor
            mask:  (C, H, W) tensor

        Returns:
            Augmented (image, mask) tuple.
        """
        if not self.is_train:
            return image, mask

        p = self.params

        # Elastic deformation
        if p.get("do_elastic", False):
            image, mask = elastic_deformation(
                image, mask,
                alpha=p["elastic_deform_alpha"],
                sigma=p["elastic_deform_sigma"],
                p=p["p_eldef"],
            )

        # Rotation
        if p.get("do_rotation", False):
            image, mask = random_rotation(
                image, mask,
                angle_range=p["rotation_range"],
                p=p["p_rot"],
            )

        # Scaling
        if p.get("do_scaling", False):
            image, mask = random_scale(
                image, mask,
                scale_range=p["scale_range"],
                p=p["p_scale"],
            )

        # Gamma (image only)
        if p.get("do_gamma", False):
            image = gamma_augmentation(
                image,
                gamma_range=p["gamma_range"],
                retain_stats=p.get("gamma_retain_stats", True),
                p=p["p_gamma"],
            )

        # Mirror
        if p.get("do_mirror", False):
            image, mask = random_mirror(
                image, mask,
                axes=p["mirror_axes"],
            )

        # Brightness
        if p.get("do_brightness", False):
            image = brightness_augmentation(
                image,
                mu=p.get("brightness_mu", 0.0),
                sigma=p.get("brightness_sigma", 0.1),
                p=p.get("p_brightness", 0.15),
            )

        return image, mask
