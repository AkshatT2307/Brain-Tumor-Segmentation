"""
Pure functions for Dice, HD95, IoU, and NSD.

Takes numpy arrays of prediction and ground truth. HD95 uses
scipy.spatial.distance. All metrics computed per sub-region (WT, TC, ET).

Reference: Project proposal Section 6.2.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import directed_hausdorff


def dice_score(pred, gt):
    """
    Dice Similarity Coefficient: 2|P∩G| / (|P| + |G|).

    Args:
        pred: binary numpy array.
        gt:   binary numpy array.

    Returns:
        Float Dice score in [0, 1].
    """
    intersection = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()

    if total == 0:
        return 1.0 if gt.sum() == 0 else 0.0

    return (2.0 * intersection) / total


def iou_score(pred, gt):
    """
    Intersection over Union (Jaccard index).

    Args:
        pred: binary numpy array.
        gt:   binary numpy array.

    Returns:
        Float IoU in [0, 1].
    """
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    if union == 0:
        return 1.0 if gt.sum() == 0 else 0.0

    return intersection / union


def hausdorff_95(pred, gt, voxel_spacing=(1.0, 1.0, 1.0)):
    """
    95th percentile Hausdorff distance.

    Computes surface-to-surface distances between prediction and GT
    boundaries, then returns the 95th percentile.

    Args:
        pred:          binary numpy array.
        gt:            binary numpy array.
        voxel_spacing: physical spacing of voxels (for mm conversion).

    Returns:
        Float HD95 distance. Returns 0 if both are empty, inf if only
        one is empty.
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        return np.inf

    # Extract surface points (boundary voxels)
    pred_surface = _get_surface_points(pred, voxel_spacing)
    gt_surface = _get_surface_points(gt, voxel_spacing)

    if len(pred_surface) == 0 or len(gt_surface) == 0:
        return np.inf

    # Compute surface-to-surface distances using EDT
    pred_dist = distance_transform_edt(~pred, sampling=voxel_spacing)
    gt_dist = distance_transform_edt(~gt, sampling=voxel_spacing)

    # Distances from GT surface to pred
    gt_surface_coords = np.where(
        _get_boundary_mask(gt)
    )
    dist_gt_to_pred = pred_dist[gt_surface_coords]

    # Distances from pred surface to GT
    pred_surface_coords = np.where(
        _get_boundary_mask(pred)
    )
    dist_pred_to_gt = gt_dist[pred_surface_coords]

    # Combine and get 95th percentile
    all_distances = np.concatenate([dist_gt_to_pred, dist_pred_to_gt])

    return np.percentile(all_distances, 95)


def normalized_surface_distance(pred, gt, tolerance=1.0,
                                voxel_spacing=(1.0, 1.0, 1.0)):
    """
    Normalized Surface Distance (NSD).

    Fraction of predicted surface within tolerance τ of GT surface.
    Official BraTS 2023+ metric.

    Args:
        pred:          binary numpy array.
        gt:            binary numpy array.
        tolerance:     distance tolerance in mm.
        voxel_spacing: physical spacing of voxels.

    Returns:
        Float NSD in [0, 1].
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0

    # Boundary masks
    pred_boundary = _get_boundary_mask(pred)
    gt_boundary = _get_boundary_mask(gt)

    n_pred_boundary = pred_boundary.sum()
    n_gt_boundary = gt_boundary.sum()

    if n_pred_boundary == 0 and n_gt_boundary == 0:
        return 1.0

    # EDT from boundaries
    pred_dist = distance_transform_edt(~pred_boundary, sampling=voxel_spacing)
    gt_dist = distance_transform_edt(~gt_boundary, sampling=voxel_spacing)

    # Fraction of GT boundary within tolerance of pred
    gt_to_pred = gt_dist[np.where(pred_boundary)] if n_pred_boundary > 0 else np.array([])
    pred_to_gt = pred_dist[np.where(gt_boundary)] if n_gt_boundary > 0 else np.array([])

    n_pred_within = (gt_to_pred <= tolerance).sum() if len(gt_to_pred) > 0 else 0
    n_gt_within = (pred_to_gt <= tolerance).sum() if len(pred_to_gt) > 0 else 0

    total_boundary = n_pred_boundary + n_gt_boundary
    if total_boundary == 0:
        return 1.0

    return (n_pred_within + n_gt_within) / total_boundary


def _get_boundary_mask(binary_mask):
    """Extract boundary voxels (surface) from a binary mask."""
    from scipy.ndimage import binary_erosion

    eroded = binary_erosion(binary_mask)
    return np.logical_xor(binary_mask, eroded)


def _get_surface_points(binary_mask, voxel_spacing=(1.0, 1.0, 1.0)):
    """Get surface point coordinates scaled by voxel spacing."""
    boundary = _get_boundary_mask(binary_mask)
    coords = np.array(np.where(boundary)).T  # (N, ndim)
    # Scale by voxel spacing
    coords = coords.astype(float) * np.array(voxel_spacing)
    return coords


# ── Per-Region Metrics ──────────────────────────────────────────────────

REGION_NAMES = ["WT", "TC", "ET"]


def compute_all_metrics(pred_volume, gt_volume, voxel_spacing=(1, 1, 1),
                        nsd_tolerance=1.0):
    """
    Compute all 4 metrics for all 3 BraTS regions.

    Args:
        pred_volume: (3, H, W, D) binary prediction.
        gt_volume:   (3, H, W, D) binary ground truth.
        voxel_spacing: physical voxel spacing.
        nsd_tolerance: NSD tolerance in mm.

    Returns:
        dict of {region: {metric: value}} for all regions and metrics.
    """
    results = {}
    n_regions = pred_volume.shape[0]

    for c in range(n_regions):
        region = REGION_NAMES[c] if c < len(REGION_NAMES) else f"R{c}"
        pred = pred_volume[c]
        gt = gt_volume[c]

        results[region] = {
            "dice": dice_score(pred, gt),
            "iou": iou_score(pred, gt),
            "hd95": hausdorff_95(pred, gt, voxel_spacing),
            "nsd": normalized_surface_distance(
                pred, gt, nsd_tolerance, voxel_spacing
            ),
        }

    return results
