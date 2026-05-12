"""
Connected Component Analysis (CCA) post-processing.

Keeps only the largest connected component per sub-region (WT, TC, ET)
to remove small spurious false-positive predictions.

Reference: Project proposal Section 5.5.
"""

import numpy as np
from scipy.ndimage import label as scipy_label


def keep_largest_component(binary_mask):
    """
    Keep only the largest connected component in a 3D binary mask.

    Args:
        binary_mask: (H, W, D) binary numpy array.

    Returns:
        (H, W, D) binary array with only the largest component.
    """
    if binary_mask.sum() == 0:
        return binary_mask

    labeled, n_components = scipy_label(binary_mask)

    if n_components <= 1:
        return binary_mask

    # Find the largest component
    component_sizes = np.bincount(labeled.ravel())
    component_sizes[0] = 0  # Ignore background
    largest_label = component_sizes.argmax()

    return (labeled == largest_label).astype(binary_mask.dtype)


def postprocess_volume(binary_volume):
    """
    Apply CCA to each sub-region channel independently.

    Args:
        binary_volume: (C, H, W, D) binary prediction volume
                       where C = [WT, TC, ET].

    Returns:
        (C, H, W, D) post-processed binary volume.
    """
    C = binary_volume.shape[0]
    result = np.zeros_like(binary_volume)

    for c in range(C):
        result[c] = keep_largest_component(binary_volume[c])

    return result


def enforce_region_hierarchy(binary_volume):
    """
    Enforce the BraTS region hierarchy: ET ⊂ TC ⊂ WT.

    After independent per-region CCA, ensure that:
    - Any ET voxel is also TC
    - Any TC voxel is also WT

    Args:
        binary_volume: (3, H, W, D) with channels [WT, TC, ET].

    Returns:
        (3, H, W, D) with hierarchy enforced.
    """
    wt, tc, et = binary_volume[0], binary_volume[1], binary_volume[2]

    # ET must be inside TC
    et = et * tc

    # TC must be inside WT
    tc = np.maximum(tc, et)
    wt = np.maximum(wt, tc)

    return np.stack([wt, tc, et], axis=0)
