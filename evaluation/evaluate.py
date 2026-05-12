"""
Full evaluation pipeline. Loads predictions, calls metrics, aggregates
per-region results, and saves a CSV report.

Reference: Project proposal Section 6.
"""

import os
import csv
import numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon

from evaluation.metrics import compute_all_metrics, REGION_NAMES


def evaluate_volume(pred_volume, gt_volume, voxel_spacing=(1, 1, 1),
                    nsd_tolerance=1.0):
    """
    Evaluate a single volume prediction against ground truth.

    Args:
        pred_volume: (3, H, W, D) binary prediction.
        gt_volume:   (3, H, W, D) binary ground truth.
        voxel_spacing: physical voxel spacing.
        nsd_tolerance: NSD tolerance in mm.

    Returns:
        dict of per-region metrics.
    """
    return compute_all_metrics(pred_volume, gt_volume, voxel_spacing,
                               nsd_tolerance)


def evaluate_dataset(predictions, ground_truths, volume_ids=None,
                     voxel_spacing=(1, 1, 1), nsd_tolerance=1.0):
    """
    Evaluate all volumes in a dataset.

    Args:
        predictions:  list of (3, H, W, D) binary prediction volumes.
        ground_truths: list of (3, H, W, D) binary GT volumes.
        volume_ids:   optional list of volume identifiers.
        voxel_spacing: physical voxel spacing.
        nsd_tolerance: NSD tolerance in mm.

    Returns:
        per_volume: list of per-volume metric dicts.
        summary:    dict of {region: {metric: {"mean": ..., "std": ...}}}.
    """
    if volume_ids is None:
        volume_ids = list(range(len(predictions)))

    per_volume = []
    for i, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        metrics = evaluate_volume(pred, gt, voxel_spacing, nsd_tolerance)
        metrics["volume_id"] = volume_ids[i]
        per_volume.append(metrics)

    # Aggregate statistics
    summary = {}
    for region in REGION_NAMES:
        summary[region] = {}
        for metric in ["dice", "iou", "hd95", "nsd"]:
            values = [v[region][metric] for v in per_volume
                      if not np.isinf(v[region][metric])]
            summary[region][metric] = {
                "mean": np.mean(values) if values else 0.0,
                "std": np.std(values) if values else 0.0,
                "median": np.median(values) if values else 0.0,
                "n": len(values),
            }

    return per_volume, summary


def statistical_comparison(results_a, results_b, metric="dice"):
    """
    Paired Wilcoxon signed-rank test between two sets of results.

    Reference: Section 6.2 — "Statistical comparisons between
    configurations use paired Wilcoxon signed-rank tests."

    Args:
        results_a: list of per-volume metric dicts (config A).
        results_b: list of per-volume metric dicts (config B).
        metric:    which metric to compare.

    Returns:
        dict of {region: {"statistic": ..., "p_value": ..., "significant": ...}}.
    """
    stats = {}
    for region in REGION_NAMES:
        vals_a = [v[region][metric] for v in results_a
                  if not np.isinf(v[region][metric])]
        vals_b = [v[region][metric] for v in results_b
                  if not np.isinf(v[region][metric])]

        min_len = min(len(vals_a), len(vals_b))
        vals_a = vals_a[:min_len]
        vals_b = vals_b[:min_len]

        if min_len < 5:
            stats[region] = {
                "statistic": None, "p_value": None,
                "significant": False, "n": min_len,
            }
            continue

        try:
            stat, p_val = wilcoxon(vals_a, vals_b)
            stats[region] = {
                "statistic": float(stat),
                "p_value": float(p_val),
                "significant": p_val < 0.05,
                "n": min_len,
            }
        except Exception:
            stats[region] = {
                "statistic": None, "p_value": None,
                "significant": False, "n": min_len,
            }

    return stats


def save_results_csv(per_volume, summary, output_path):
    """
    Save evaluation results to CSV.

    Creates two CSV files:
    - per_volume.csv: metrics per volume per region.
    - summary.csv: aggregated mean ± std per region.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Per-volume CSV
    pv_path = output_path.replace(".csv", "_per_volume.csv")
    with open(pv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["volume_id", "region", "dice", "iou", "hd95", "nsd"])
        for vol in per_volume:
            vid = vol.get("volume_id", "")
            for region in REGION_NAMES:
                if region in vol:
                    m = vol[region]
                    writer.writerow([
                        vid, region,
                        f"{m['dice']:.4f}",
                        f"{m['iou']:.4f}",
                        f"{m['hd95']:.2f}",
                        f"{m['nsd']:.4f}",
                    ])

    # Summary CSV
    sum_path = output_path.replace(".csv", "_summary.csv")
    with open(sum_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["region", "metric", "mean", "std", "median", "n"])
        for region in REGION_NAMES:
            for metric in ["dice", "iou", "hd95", "nsd"]:
                s = summary[region][metric]
                writer.writerow([
                    region, metric,
                    f"{s['mean']:.4f}",
                    f"{s['std']:.4f}",
                    f"{s['median']:.4f}",
                    s["n"],
                ])

    return pv_path, sum_path
