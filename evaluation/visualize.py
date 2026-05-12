"""
Visualization utilities for BraTS segmentation results.

Generates overlay plots, metric comparison charts, and training
curve visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap


# BraTS region colors
REGION_COLORS = {
    "WT": "#FFD700",  # Gold
    "TC": "#FF4500",  # OrangeRed
    "ET": "#00CED1",  # DarkTurquoise
}


def plot_segmentation_overlay(image_slice, gt_mask, pred_mask=None,
                              alpha=0.4, save_path=None):
    """
    Overlay segmentation masks on an image slice.

    Args:
        image_slice:  (H, W) grayscale image (e.g., FLAIR).
        gt_mask:      (3, H, W) ground truth [WT, TC, ET].
        pred_mask:    (3, H, W) prediction (optional).
        alpha:        overlay transparency.
        save_path:    path to save figure.
    """
    n_cols = 2 if pred_mask is not None else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 6))

    if n_cols == 1:
        axes = [axes]

    # Create RGB overlay
    for ax, mask, title in zip(
        axes,
        [gt_mask] + ([pred_mask] if pred_mask is not None else []),
        ["Ground Truth"] + (["Prediction"] if pred_mask is not None else []),
    ):
        ax.imshow(image_slice, cmap="gray", interpolation="nearest")

        # Overlay each region
        overlay = np.zeros((*image_slice.shape, 4))
        colors = [
            (1.0, 0.84, 0.0, alpha),   # WT: gold
            (1.0, 0.27, 0.0, alpha),   # TC: red
            (0.0, 0.81, 0.82, alpha),  # ET: turquoise
        ]

        for c in range(min(3, mask.shape[0])):
            region_mask = mask[c] > 0.5
            for ch in range(4):
                overlay[:, :, ch] = np.where(
                    region_mask, colors[c][ch], overlay[:, :, ch],
                )

        ax.imshow(overlay)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.axis("off")

    # Legend
    patches = [
        mpatches.Patch(color=REGION_COLORS[r], label=r)
        for r in ["WT", "TC", "ET"]
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=12)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_metrics_comparison(summaries, strategy_names, save_path=None):
    """
    Bar chart comparing metrics across strategies.

    Args:
        summaries:      list of summary dicts from evaluate_dataset().
        strategy_names: list of strategy names.
        save_path:      path to save figure.
    """
    metrics = ["dice", "iou", "hd95", "nsd"]
    regions = ["WT", "TC", "ET"]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    for ax, metric in zip(axes, metrics):
        x = np.arange(len(regions))
        width = 0.8 / len(strategy_names)

        for i, (summary, name) in enumerate(zip(summaries, strategy_names)):
            means = [summary[r][metric]["mean"] for r in regions]
            stds = [summary[r][metric]["std"] for r in regions]
            offset = (i - len(strategy_names) / 2 + 0.5) * width
            ax.bar(x + offset, means, width, yerr=stds,
                   label=name, capsize=3, alpha=0.85)

        ax.set_xlabel("Region", fontsize=12)
        ax.set_ylabel(metric.upper(), fontsize=12)
        ax.set_title(metric.upper(), fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(regions)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_training_curves(log_dict, save_path=None):
    """
    Plot training loss curves with phase transitions.

    Args:
        log_dict: dict from TrainingLogger.get_history().
        save_path: path to save figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = log_dict.get("epoch", [])
    train_loss = log_dict.get("train_loss", [])
    lr = log_dict.get("lr", [])
    phases = log_dict.get("phase", [])

    # Loss curve
    ax = axes[0]
    ax.plot(epochs, train_loss, "b-", linewidth=1.5, label="Train Loss")

    if "val_epoch" in log_dict and "val_loss" in log_dict:
        ax.plot(log_dict["val_epoch"], log_dict["val_loss"],
                "ro-", markersize=4, label="Val Loss")

    # Phase boundaries
    if phases:
        phase_changes = []
        for i in range(1, len(phases)):
            if phases[i] != phases[i - 1]:
                phase_changes.append(epochs[i])
        for pc in phase_changes:
            ax.axvline(x=pc, color="gray", linestyle="--", alpha=0.7)
            ax.text(pc, ax.get_ylim()[1] * 0.95, f"Phase {phases[epochs.index(pc)]}",
                    ha="center", fontsize=9, color="gray")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Training Loss", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)

    # LR curve
    ax = axes[1]
    ax.plot(epochs, lr, "g-", linewidth=1.5)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Learning Rate", fontsize=12)
    ax.set_title("Learning Rate Schedule", fontsize=14, fontweight="bold")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
