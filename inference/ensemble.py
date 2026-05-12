"""
Cross-strategy test-time ensemble.

Averages softmax probability volumes from 2D, triplanar, and Z-stack
models before thresholding. This is motivated by the hypothesis that
different strategies make spatially uncorrelated boundary errors.

Reference: Project proposal Section 5.7.
"""

import numpy as np


def ensemble_predictions(prob_volumes, weights=None, threshold=0.5):
    """
    Ensemble multiple probability volumes via weighted averaging.

    Args:
        prob_volumes: list of (C, H, W, D) probability volumes,
                      one per strategy.
        weights:      optional list of floats for weighted averaging.
                      Default: equal weights.
        threshold:    binarization threshold after averaging.

    Returns:
        ensemble_probs:  (C, H, W, D) averaged probability volume.
        ensemble_binary: (C, H, W, D) binary prediction.
    """
    n_models = len(prob_volumes)

    if weights is None:
        weights = [1.0 / n_models] * n_models
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    # Weighted average
    ensemble_probs = np.zeros_like(prob_volumes[0])
    for vol, w in zip(prob_volumes, weights):
        ensemble_probs += w * vol

    # Binarize
    ensemble_binary = (ensemble_probs >= threshold).astype(np.uint8)

    return ensemble_probs, ensemble_binary


def load_and_ensemble(prediction_paths, weights=None, threshold=0.5):
    """
    Load saved probability volumes from disk and ensemble them.

    Args:
        prediction_paths: list of .npy file paths containing probability
                         volumes.
        weights:          optional ensemble weights.
        threshold:        binarization threshold.

    Returns:
        ensemble_probs, ensemble_binary
    """
    prob_volumes = [np.load(p) for p in prediction_paths]
    return ensemble_predictions(prob_volumes, weights, threshold)
