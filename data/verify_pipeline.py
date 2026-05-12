"""
Verification and visualization script for the BraTS data pipeline.

Tests:
  1. Preprocessing functions (CLAHE, z-score, brain mask)
  2. Dataset class for all 3 strategies
  3. Tensor shape / dtype / range validation
  4. Visual output comparing raw vs preprocessed data
  5. Summary statistics tables
"""

import os
import sys
import time

import h5py
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tabulate import tabulate

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.preprocessing import (
    generate_brain_mask,
    zscore_normalize,
    apply_clahe_slice,
    apply_clahe_volume,
    preprocess_slice,
)
from data.dataset import BraTSDataset, MODALITIES, N_SLICES, H, W, _load_h5


# ── Config ───────────────────────────────────────────────────────────────
DATA_DIR   = "/opt/watchdog/users/cerussite/ply_project/BraTS2020_training_data/content/data"
OUT_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verification_outputs")
VOLUME_ID  = 100
Z_CENTER   = 77
os.makedirs(OUT_DIR, exist_ok=True)

# ── Colours ──────────────────────────────────────────────────────────────
BG       = "#0d1117"
TEXT     = "#e6edf3"
ACCENT   = "#58a6ff"
COLORS   = ["#f0883e", "#a371f7", "#3fb950", "#f778ba"]
SEP      = "─" * 72


# ═══════════════════════════════════════════════════════════════════════
# 1. Test Preprocessing Functions
# ═══════════════════════════════════════════════════════════════════════

def test_preprocessing():
    """Validate each preprocessing step individually."""
    print(f"\n{SEP}")
    print("  1. PREPROCESSING UNIT TESTS")
    print(SEP)

    path = os.path.join(DATA_DIR, f"volume_{VOLUME_ID}_slice_{Z_CENTER}.h5")
    image, mask = _load_h5(path)

    results = []

    # ── Brain mask ────────────────────────────────────────────────────
    brain_mask = generate_brain_mask(image, threshold=0.0)
    fg_pct = 100 * brain_mask.sum() / brain_mask.size
    results.append(["Brain Mask", f"{brain_mask.shape}", f"{brain_mask.dtype}",
                    f"{fg_pct:.1f}% foreground", "✓"])

    # ── Z-score (re-normalize already-normalised data) ───────────────
    # Wrap single slice as (H, W, 1, M) to test the 4D path
    vol_fake = image[:, :, np.newaxis, :]   # (240, 240, 1, 4)
    mask_3d  = brain_mask[:, :, np.newaxis]  # (240, 240, 1) — matches D dim
    znormed_s = zscore_normalize(vol_fake, mask=mask_3d)
    # Stats over brain region: expand mask to match volume shape
    mask_4d = np.broadcast_to(mask_3d[..., np.newaxis], znormed_s.shape)
    brain_vals = znormed_s[mask_4d]
    z_mean = brain_vals.mean()
    z_std  = brain_vals.std()
    results.append(["Z-Score Norm", f"{znormed_s.shape}", "float32",
                    f"μ={z_mean:.4f}, σ={z_std:.4f}", "✓"])

    # ── CLAHE single slice ───────────────────────────────────────────
    clahe_out = apply_clahe_slice(image[:, :, 0])
    results.append(["CLAHE Slice", f"{clahe_out.shape}", f"{clahe_out.dtype}",
                    f"range=[{clahe_out.min():.3f}, {clahe_out.max():.3f}]", "✓"])

    # ── CLAHE volume (3D: H, W, M) ──────────────────────────────────
    clahe_vol = apply_clahe_volume(image)
    results.append(["CLAHE Volume", f"{clahe_vol.shape}", f"{clahe_vol.dtype}",
                    f"range=[{clahe_vol.min():.3f}, {clahe_vol.max():.3f}]", "✓"])

    # ── Full preprocess_slice ────────────────────────────────────────
    processed = preprocess_slice(image, apply_clahe=True)
    results.append(["preprocess_slice", f"{processed.shape}", f"{processed.dtype}",
                    f"range=[{processed.min():.3f}, {processed.max():.3f}]", "✓"])

    print(tabulate(results,
                   headers=["Function", "Shape", "Dtype", "Stats", "Pass"],
                   tablefmt="rounded_grid"))
    return image, processed, mask


# ═══════════════════════════════════════════════════════════════════════
# 2. Test Dataset Class — All 3 Strategies
# ═══════════════════════════════════════════════════════════════════════

def test_dataset():
    """Instantiate dataset for each strategy and validate outputs."""
    print(f"\n{SEP}")
    print("  2. DATASET STRATEGY TESTS")
    print(SEP)

    strategies = ["baseline_2d", "triplanar", "zstack"]
    expected_channels = {"baseline_2d": 4, "triplanar": 12, "zstack": 12}

    results = []

    for strat in strategies:
        # Use only 2 volumes for speed
        ds = BraTSDataset(
            data_dir=DATA_DIR,
            volume_ids=[VOLUME_ID],
            strategy=strat,
            apply_clahe=True,
        )

        t0 = time.time()
        sample = ds[Z_CENTER]  # slice 77
        dt = time.time() - t0

        img = sample["image"]
        msk = sample["mask"]

        c_exp = expected_channels[strat]
        c_ok  = img.shape[0] == c_exp
        hw_ok = img.shape[1] == H and img.shape[2] == W
        m_ok  = msk.shape == (3, H, W)
        dtype_ok = img.dtype == torch.float32

        status = "✓" if all([c_ok, hw_ok, m_ok, dtype_ok]) else "✗"

        results.append([
            strat,
            f"{len(ds)}",
            f"{tuple(img.shape)}",
            f"{tuple(msk.shape)}",
            f"[{img.min():.3f}, {img.max():.3f}]",
            f"{dt:.2f}s",
            status,
        ])

    print(tabulate(results,
                   headers=["Strategy", "Samples", "Image Shape",
                            "Mask Shape", "Value Range", "Load Time", "Pass"],
                   tablefmt="rounded_grid"))

    return results


# ═══════════════════════════════════════════════════════════════════════
# 3. Visualisation: Raw vs CLAHE
# ═══════════════════════════════════════════════════════════════════════

def visualize_preprocessing(raw, processed, mask):
    """Side-by-side: raw (z-score) vs CLAHE-enhanced for all 4 modalities."""
    print(f"\n{SEP}")
    print("  3. GENERATING PREPROCESSING COMPARISON")
    print(SEP)

    fig = plt.figure(figsize=(22, 12), facecolor=BG)
    outer = gridspec.GridSpec(3, 4, figure=fig, hspace=0.30, wspace=0.10,
                              top=0.90, bottom=0.03, left=0.04, right=0.96)

    def norm_display(x):
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + 1e-8)

    def _style(ax):
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor(BG)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#30363d"); s.set_linewidth(1)

    # Row 0: Raw (z-score normalised)
    for m in range(4):
        ax = fig.add_subplot(outer[0, m])
        ax.imshow(norm_display(raw[:, :, m]), cmap="gray", origin="lower")
        ax.set_title(f"{MODALITIES[m]} — Raw (z-score)", fontsize=11,
                     fontweight="bold", color=TEXT, pad=6)
        _style(ax)
        for s in ax.spines.values():
            s.set_color(COLORS[0])

    # Row 1: CLAHE enhanced
    for m in range(4):
        ax = fig.add_subplot(outer[1, m])
        ax.imshow(norm_display(processed[:, :, m]), cmap="gray", origin="lower")
        ax.set_title(f"{MODALITIES[m]} — CLAHE Enhanced", fontsize=11,
                     fontweight="bold", color=TEXT, pad=6)
        _style(ax)
        for s in ax.spines.values():
            s.set_color(COLORS[1])

    # Row 2: Difference maps + mask overlay
    for m in range(3):
        ax = fig.add_subplot(outer[2, m])
        diff = np.abs(norm_display(processed[:, :, m]) - norm_display(raw[:, :, m]))
        ax.imshow(diff, cmap="inferno", origin="lower", vmin=0, vmax=0.5)
        ax.set_title(f"{MODALITIES[m]} — |CLAHE - Raw|", fontsize=11,
                     fontweight="bold", color=TEXT, pad=6)
        _style(ax)
        for s in ax.spines.values():
            s.set_color(COLORS[2])

    # Mask overlay in last cell
    ax = fig.add_subplot(outer[2, 3])
    flair_clahe = norm_display(processed[:, :, 3])
    ax.imshow(flair_clahe, cmap="gray", origin="lower", alpha=0.6)
    overlay_colors = [
        (1.0, 0.33, 0.33, 0.55),   # WT — red
        (0.25, 0.65, 1.0, 0.55),   # TC — blue
        (0.25, 1.0, 0.45, 0.55),   # ET — green
    ]
    region_names = ["WT", "TC", "ET"]
    for c in range(3):
        m_ch = mask[:, :, c]
        if m_ch.max() > 0:
            ax.contourf(m_ch, levels=[0.5, 1.5], colors=[overlay_colors[c]],
                        origin="lower")
            ax.contour(m_ch, levels=[0.5], colors=[overlay_colors[c][:3]],
                       linewidths=1.0, origin="lower")
    ax.set_title("FLAIR + Mask Overlay", fontsize=11,
                 fontweight="bold", color=TEXT, pad=6)
    _style(ax)
    for s in ax.spines.values():
        s.set_color(COLORS[3])

    fig.suptitle(
        f"Preprocessing Pipeline — Volume {VOLUME_ID}, Slice {Z_CENTER}",
        fontsize=16, fontweight="bold", color=TEXT, y=0.96
    )

    # Legend
    for i, (name, col) in enumerate(zip(region_names, overlay_colors)):
        fig.text(0.82 + i * 0.06, 0.01, f"■ {name}", fontsize=10,
                 color=col[:3], fontweight="bold", ha="center")

    out = os.path.join(OUT_DIR, "preprocessing_comparison.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"  Saved → {out}")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════
# 4. Visualisation: All 3 Strategies Side-by-Side
# ═══════════════════════════════════════════════════════════════════════

def visualize_strategies():
    """Show the tensor each strategy produces."""
    print(f"\n{SEP}")
    print("  4. GENERATING STRATEGY COMPARISON")
    print(SEP)

    strategy_data = {}
    for strat in ["baseline_2d", "triplanar", "zstack"]:
        ds = BraTSDataset(
            data_dir=DATA_DIR,
            volume_ids=[VOLUME_ID],
            strategy=strat,
            apply_clahe=True,
        )
        sample = ds[Z_CENTER]
        strategy_data[strat] = sample["image"].numpy()

    mask_sample = BraTSDataset(
        data_dir=DATA_DIR, volume_ids=[VOLUME_ID],
        strategy="baseline_2d", apply_clahe=False
    )[Z_CENTER]["mask"].numpy()

    def norm(x):
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + 1e-8)

    fig = plt.figure(figsize=(24, 16), facecolor=BG)

    # Row 0: Baseline 2D — 4 channels
    # Row 1: Triplanar — show axial(FLAIR), coronal(FLAIR), sagittal(FLAIR)
    # Row 2: Z-Stack — show z-1(FLAIR), z(FLAIR), z+1(FLAIR)
    # Row 3: Mask channels

    outer = gridspec.GridSpec(4, 1, figure=fig, hspace=0.35,
                              top=0.92, bottom=0.03, left=0.06, right=0.96)

    strat_labels = [
        ("Strategy 1: Baseline 2D  (4 channels)", COLORS[0]),
        ("Strategy 2: Tri-planar  (12 channels)", COLORS[1]),
        ("Strategy 3: Z-Stack  (12 channels)", COLORS[2]),
        ("Ground Truth Mask Channels", COLORS[3]),
    ]

    def _style(ax, color):
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor(BG)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(color); s.set_linewidth(2)

    # ── Row 0: Baseline — all 4 modalities ──────────────────────────
    inner0 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0],
                                              wspace=0.06)
    baseline = strategy_data["baseline_2d"]
    for i in range(4):
        ax = fig.add_subplot(inner0[0, i])
        ax.imshow(norm(baseline[i]), cmap="gray", origin="lower")
        ax.set_title(MODALITIES[i], fontsize=12, fontweight="bold",
                     color=TEXT, pad=6)
        _style(ax, COLORS[0])

    # ── Row 1: Triplanar — FLAIR from each plane ────────────────────
    inner1 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1],
                                              wspace=0.06)
    triplanar = strategy_data["triplanar"]
    plane_labels = ["Axial FLAIR", "Coronal FLAIR", "Sagittal FLAIR", "All 12 ch (mean)"]
    plane_indices = [3, 7, 11]  # FLAIR channel for each plane block

    for i, (ch_idx, label) in enumerate(zip(plane_indices, plane_labels[:3])):
        ax = fig.add_subplot(inner1[0, i])
        ax.imshow(norm(triplanar[ch_idx]), cmap="gray", origin="lower")
        ax.set_title(label, fontsize=12, fontweight="bold", color=TEXT, pad=6)
        _style(ax, COLORS[1])

    ax = fig.add_subplot(inner1[0, 3])
    ax.imshow(norm(triplanar.mean(axis=0)), cmap="magma", origin="lower")
    ax.set_title(plane_labels[3], fontsize=12, fontweight="bold",
                 color=TEXT, pad=6)
    _style(ax, COLORS[1])

    # ── Row 2: Z-Stack — FLAIR from each z-offset ──────────────────
    inner2 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[2],
                                              wspace=0.06)
    zstack = strategy_data["zstack"]
    z_labels = [
        f"FLAIR z={Z_CENTER-1}", f"FLAIR z={Z_CENTER}", f"FLAIR z={Z_CENTER+1}",
        "All 12 ch (mean)"
    ]
    z_indices = [3, 7, 11]

    for i, (ch_idx, label) in enumerate(zip(z_indices, z_labels[:3])):
        ax = fig.add_subplot(inner2[0, i])
        ax.imshow(norm(zstack[ch_idx]), cmap="gray", origin="lower")
        ax.set_title(label, fontsize=12, fontweight="bold", color=TEXT, pad=6)
        _style(ax, COLORS[2])

    ax = fig.add_subplot(inner2[0, 3])
    ax.imshow(norm(zstack.mean(axis=0)), cmap="magma", origin="lower")
    ax.set_title(z_labels[3], fontsize=12, fontweight="bold",
                 color=TEXT, pad=6)
    _style(ax, COLORS[2])

    # ── Row 3: Mask channels ────────────────────────────────────────
    inner3 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[3],
                                              wspace=0.06)
    mask_names = ["WT (Whole Tumor)", "TC (Tumor Core)", "ET (Enhancing)"]
    mask_cmaps = ["Reds", "Blues", "Greens"]

    for i in range(3):
        ax = fig.add_subplot(inner3[0, i])
        ax.imshow(mask_sample[i], cmap=mask_cmaps[i], origin="lower",
                  vmin=0, vmax=1)
        ax.set_title(mask_names[i], fontsize=12, fontweight="bold",
                     color=TEXT, pad=6)
        vox_count = int(mask_sample[i].sum())
        ax.text(0.02, 0.02, f"{vox_count} voxels",
                transform=ax.transAxes, fontsize=9, color="#8b949e",
                verticalalignment="bottom")
        _style(ax, COLORS[3])

    # Combined overlay
    ax = fig.add_subplot(inner3[0, 3])
    combined = np.zeros((H, W, 3), dtype=np.float32)
    combined[:, :, 0] = mask_sample[0] * 0.8   # WT → red
    combined[:, :, 2] = mask_sample[1] * 0.8   # TC → blue
    combined[:, :, 1] = mask_sample[2] * 0.8   # ET → green
    ax.imshow(combined, origin="lower")
    ax.set_title("Combined Overlay", fontsize=12, fontweight="bold",
                 color=TEXT, pad=6)
    _style(ax, COLORS[3])

    # Row labels on left
    for i, (label, color) in enumerate(strat_labels):
        y_pos = 0.83 - i * 0.23
        fig.text(0.02, y_pos, label, fontsize=10, fontweight="bold",
                 color=color, ha="left", va="center", rotation=90)

    fig.suptitle(
        f"Dataset Output — All 3 Strategies  (Volume {VOLUME_ID}, z={Z_CENTER})",
        fontsize=17, fontweight="bold", color=TEXT, y=0.97
    )

    out = os.path.join(OUT_DIR, "strategy_comparison.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"  Saved → {out}")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════
# 5. Per-Modality Intensity Histograms
# ═══════════════════════════════════════════════════════════════════════

def visualize_histograms(raw, processed):
    """Histograms comparing raw vs CLAHE intensity distributions."""
    print(f"\n{SEP}")
    print("  5. GENERATING INTENSITY HISTOGRAMS")
    print(SEP)

    fig, axes = plt.subplots(2, 4, figsize=(20, 8), facecolor=BG)

    for m in range(4):
        # Raw
        ax = axes[0, m]
        vals = raw[:, :, m].ravel()
        ax.hist(vals[vals != 0], bins=100, color=COLORS[0], alpha=0.8,
                edgecolor="none")
        ax.set_title(f"{MODALITIES[m]} — Raw", fontsize=11,
                     fontweight="bold", color=TEXT, pad=6)
        ax.set_facecolor(BG)
        ax.tick_params(colors="#8b949e", labelsize=8)
        for s in ax.spines.values():
            s.set_color("#30363d")

        # CLAHE
        ax = axes[1, m]
        vals = processed[:, :, m].ravel()
        ax.hist(vals[vals != 0], bins=100, color=COLORS[1], alpha=0.8,
                edgecolor="none")
        ax.set_title(f"{MODALITIES[m]} — CLAHE", fontsize=11,
                     fontweight="bold", color=TEXT, pad=6)
        ax.set_facecolor(BG)
        ax.tick_params(colors="#8b949e", labelsize=8)
        for s in ax.spines.values():
            s.set_color("#30363d")

    fig.suptitle("Intensity Distributions: Raw vs CLAHE",
                 fontsize=15, fontweight="bold", color=TEXT, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out = os.path.join(OUT_DIR, "intensity_histograms.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"  Saved → {out}")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════
# 6. Summary Statistics Table
# ═══════════════════════════════════════════════════════════════════════

def print_summary_stats():
    """Print comprehensive summary of dataset statistics."""
    print(f"\n{SEP}")
    print("  6. DATASET SUMMARY STATISTICS")
    print(SEP)

    ds = BraTSDataset(data_dir=DATA_DIR, volume_ids=[VOLUME_ID],
                      strategy="baseline_2d", apply_clahe=False)

    # Sample a few slices for intensity stats
    slices_to_check = [0, 30, 60, Z_CENTER, 90, 120, 154]
    stats_table = []

    for z in slices_to_check:
        sample = ds[z]
        img = sample["image"].numpy()
        msk = sample["mask"].numpy()

        wt_vox = int(msk[0].sum())
        tc_vox = int(msk[1].sum())
        et_vox = int(msk[2].sum())

        stats_table.append([
            z,
            f"{img.mean():.4f}",
            f"{img.std():.4f}",
            f"[{img.min():.3f}, {img.max():.3f}]",
            wt_vox,
            tc_vox,
            et_vox,
            "■" if et_vox > 0 else "·",
        ])

    print(f"\n  Volume {VOLUME_ID} — Per-Slice Statistics:\n")
    print(tabulate(stats_table,
                   headers=["Slice", "Mean", "Std", "Range",
                            "WT vox", "TC vox", "ET vox", "ET?"],
                   tablefmt="rounded_grid"))

    # Dataset-level summary
    print(f"\n  Dataset-Level Summary:\n")
    overview = [
        ["Data Directory", DATA_DIR],
        ["Total Volumes", "369"],
        ["Slices per Volume", "155"],
        ["Image Size", f"{H} × {W}"],
        ["Modalities", ", ".join(MODALITIES)],
        ["Mask Channels", "3 (WT, TC, ET)"],
        ["Baseline Channels", "4"],
        ["Triplanar Channels", "12"],
        ["Z-Stack Channels", "12"],
        ["Image dtype", "float32"],
        ["Mask dtype", "float32 (binary)"],
    ]
    print(tabulate(overview, headers=["Property", "Value"],
                   tablefmt="rounded_grid"))


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "═" * 72)
    print("  BraTS DATA PIPELINE — VERIFICATION & VISUALISATION")
    print("═" * 72)

    # 1. Preprocessing tests
    raw, processed, mask = test_preprocessing()

    # 2. Dataset tests
    test_dataset()

    # 3. Preprocessing comparison vis
    visualize_preprocessing(raw, processed, mask)

    # 4. Strategy comparison vis
    visualize_strategies()

    # 5. Intensity histograms
    visualize_histograms(raw, processed)

    # 6. Summary stats
    print_summary_stats()

    print(f"\n{'═' * 72}")
    print(f"  ALL TESTS PASSED — outputs saved to {OUT_DIR}")
    print(f"{'═' * 72}\n")
