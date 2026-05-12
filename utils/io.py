"""
NIfTI I/O utilities with affine preservation.

Handles loading and saving segmentation volumes so output predictions
align correctly with the original imaging volume.
"""

import numpy as np
import nibabel as nib
import os


def load_nifti(path):
    """
    Load a NIfTI file and return data + affine.

    Args:
        path: path to .nii or .nii.gz file.

    Returns:
        data:   numpy array.
        affine: 4×4 affine matrix.
        header: NIfTI header.
    """
    img = nib.load(path)
    return img.get_fdata(), img.affine.copy(), img.header


def save_nifti(data, affine, path, header=None):
    """
    Save a numpy array as a NIfTI file with the given affine.

    Args:
        data:   numpy array to save.
        affine: 4×4 affine matrix.
        path:   output path (.nii.gz).
        header: optional NIfTI header.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = nib.Nifti1Image(data.astype(np.float32), affine, header)
    nib.save(img, path)


def save_prediction_as_nifti(pred_volume, reference_path, output_path):
    """
    Save a prediction volume as NIfTI using the reference volume's affine.

    Args:
        pred_volume:    (C, H, W, D) or (H, W, D) binary prediction.
        reference_path: path to the original NIfTI for affine extraction.
        output_path:    path to save the prediction .nii.gz.
    """
    _, affine, header = load_nifti(reference_path)

    if pred_volume.ndim == 4:
        # Convert from (C, H, W, D) to BraTS label format
        pred_labels = regions_to_labels(pred_volume)
    else:
        pred_labels = pred_volume

    save_nifti(pred_labels, affine, output_path, header)


def regions_to_labels(region_volume):
    """
    Convert (3, H, W, D) region masks [WT, TC, ET] to a BraTS label volume.

    BraTS labels:
      0 = background
      1 = necrotic/non-enhancing tumor (TC minus ET)
      2 = peritumoral edema (WT minus TC)
      3 = enhancing tumor (ET)

    Args:
        region_volume: (3, H, W, D) with channels [WT, TC, ET].

    Returns:
        (H, W, D) integer label volume.
    """
    wt, tc, et = region_volume[0], region_volume[1], region_volume[2]

    labels = np.zeros_like(wt, dtype=np.uint8)
    labels[wt > 0.5] = 2   # Edema (WT minus TC)
    labels[tc > 0.5] = 1   # Necrotic core (TC minus ET)
    labels[et > 0.5] = 3   # Enhancing tumor

    return labels


def labels_to_regions(label_volume):
    """
    Convert a BraTS label volume to (3, H, W, D) region masks.

    Args:
        label_volume: (H, W, D) integer labels {0, 1, 2, 3}.

    Returns:
        (3, H, W, D) binary masks for [WT, TC, ET].
    """
    wt = (label_volume > 0).astype(np.uint8)           # 1 + 2 + 3
    tc = np.isin(label_volume, [1, 3]).astype(np.uint8) # 1 + 3
    et = (label_volume == 3).astype(np.uint8)           # 3

    return np.stack([wt, tc, et], axis=0)
