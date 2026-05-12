"""
PyTorch Dataset class. Loads all 4 modalities + segmentation label for a
patient, calls preprocessing, then returns the tensor in the correct shape
for whichever input strategy is being used (4, 12, or 12 channels).
Controlled by a `strategy` argument.

Data format (pre-sliced h5):
    image: (240, 240, 4)  — T1, T1ce, T2, FLAIR (z-score normalised)
    mask:  (240, 240, 3)  — 3 binary channels (WT, TC, ET)

Strategies:
    'baseline_2d' — single axial slice → (4, H, W)
    'triplanar'   — axial + coronal + sagittal → (12, H, W)
    'zstack'      — z-1, z, z+1 axial slices → (12, H, W)
"""

import os
import glob

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from skimage.transform import resize

from data.preprocessing import preprocess_slice


# ── Constants ────────────────────────────────────────────────────────────

MODALITIES  = ["T1", "T1ce", "T2", "FLAIR"]
N_SLICES    = 155
H, W        = 240, 240
STRATEGIES  = ("baseline_2d", "triplanar", "zstack")


# ── Helpers ──────────────────────────────────────────────────────────────

def _h5_path(data_dir: str, volume_id: int, z: int) -> str:
    return os.path.join(data_dir, f"volume_{volume_id}_slice_{z}.h5")


def _load_h5(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load image (H,W,4) and mask (H,W,3) from an h5 file."""
    with h5py.File(path, "r") as f:
        image = f["image"][:]
        mask  = f["mask"][:]
    return image.astype(np.float32), mask.astype(np.float32)


def _discover_volumes(data_dir: str) -> list[int]:
    """Return sorted list of unique volume IDs present in data_dir."""
    files = glob.glob(os.path.join(data_dir, "volume_*_slice_0.h5"))
    ids = []
    for f in files:
        base = os.path.basename(f)
        vol_id = int(base.split("_")[1])
        ids.append(vol_id)
    return sorted(ids)


# ── Dataset ──────────────────────────────────────────────────────────────

class BraTSDataset(Dataset):
    """
    BraTS 2020 dataset from pre-sliced h5 files.

    Each sample is a single axial slice index.  The `strategy` argument
    controls how that slice is expanded into the model input tensor:

        baseline_2d  →  (4, 240, 240)    single slice, 4 modalities
        triplanar    →  (12, 240, 240)   axial + coronal + sagittal
        zstack       →  (12, 240, 240)   z-1, z, z+1 slices

    Args:
        data_dir:     path to the directory containing h5 files.
        volume_ids:   list of volume IDs to include (None → all).
        strategy:     one of 'baseline_2d', 'triplanar', 'zstack'.
        apply_clahe:  whether to apply CLAHE during preprocessing.
        transform:    optional callable for data augmentation.
    """

    def __init__(self,
                 data_dir: str,
                 volume_ids: list[int] | None = None,
                 strategy: str = "baseline_2d",
                 apply_clahe: bool = True,
                 transform=None):

        assert strategy in STRATEGIES, \
            f"Unknown strategy '{strategy}'. Choose from {STRATEGIES}"

        self.data_dir    = data_dir
        self.strategy    = strategy
        self.apply_clahe = apply_clahe
        self.transform   = transform

        if volume_ids is None:
            volume_ids = _discover_volumes(data_dir)
        self.volume_ids = volume_ids

        # Build flat index: (volume_id, slice_idx)
        self.samples: list[tuple[int, int]] = []
        for vid in self.volume_ids:
            for z in range(N_SLICES):
                path = _h5_path(data_dir, vid, z)
                if os.path.exists(path):
                    self.samples.append((vid, z))

    # ── length / getitem ─────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        vol_id, z = self.samples[idx]

        if self.strategy == "baseline_2d":
            image, mask = self._get_baseline_2d(vol_id, z)
        elif self.strategy == "triplanar":
            image, mask = self._get_triplanar(vol_id, z)
        elif self.strategy == "zstack":
            image, mask = self._get_zstack(vol_id, z)

        image = torch.from_numpy(image)
        mask = torch.from_numpy(mask)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        return {
            "image":     image,
            "mask":      mask,
            "volume_id": vol_id,
            "slice_idx": z,
        }

    # ── Strategy-specific extraction ─────────────────────────────────────

    def _load_and_preprocess(self, vol_id: int, z: int):
        """Load a slice and apply preprocessing."""
        path = _h5_path(self.data_dir, vol_id, z)
        image, mask = _load_h5(path)
        image = preprocess_slice(image, apply_clahe=self.apply_clahe)
        return image, mask

    def _get_baseline_2d(self, vol_id: int, z: int):
        """
        Strategy 1 — Single axial slice.
        Returns: image (4, H, W), mask (3, H, W)
        """
        image, mask = self._load_and_preprocess(vol_id, z)
        # (H, W, C) → (C, H, W)
        image = image.transpose(2, 0, 1)
        mask  = mask.transpose(2, 0, 1)
        return image, mask

    def _get_triplanar(self, vol_id: int, z: int):
        """
        Strategy 2 — Tri-planar concatenation.

        Reconstructs the coronal (y = H//2) and sagittal (x = W//2) views
        from all 155 axial slices, resizes them to (H, W), and concatenates
        with the axial slice → (12, H, W).

        Returns: image (12, H, W), mask (3, H, W)
        """
        # Axial slice
        image_ax, mask = self._load_and_preprocess(vol_id, z)

        y_idx = H // 2
        x_idx = W // 2

        # Reconstruct coronal row and sagittal column across all slices
        coronal_strip  = np.zeros((W, N_SLICES, 4), dtype=np.float32)
        sagittal_strip = np.zeros((H, N_SLICES, 4), dtype=np.float32)

        for zz in range(N_SLICES):
            path = _h5_path(self.data_dir, vol_id, zz)
            img_zz, _ = _load_h5(path)
            img_zz = preprocess_slice(img_zz, apply_clahe=self.apply_clahe)
            coronal_strip[:, zz, :]  = img_zz[y_idx, :, :]
            sagittal_strip[:, zz, :] = img_zz[:, x_idx, :]

        # Resize to (H, W) per modality
        coronal_resized  = np.zeros((H, W, 4), dtype=np.float32)
        sagittal_resized = np.zeros((H, W, 4), dtype=np.float32)
        for m in range(4):
            coronal_resized[:, :, m]  = resize(
                coronal_strip[:, :, m], (H, W),
                anti_aliasing=True, preserve_range=True
            ).astype(np.float32)
            sagittal_resized[:, :, m] = resize(
                sagittal_strip[:, :, m], (H, W),
                anti_aliasing=True, preserve_range=True
            ).astype(np.float32)

        # Concatenate: axial(4) + coronal(4) + sagittal(4) = 12 channels
        image = np.concatenate([
            image_ax.transpose(2, 0, 1),
            coronal_resized.transpose(2, 0, 1),
            sagittal_resized.transpose(2, 0, 1),
        ], axis=0)

        mask = mask.transpose(2, 0, 1)
        return image, mask

    def _get_zstack(self, vol_id: int, z: int):
        """
        Strategy 3 — Z-stack (neighbouring slices).

        Loads slices z-1, z, z+1 and stacks them → (12, H, W).
        At volume boundaries, the edge slice is repeated.

        Returns: image (12, H, W), mask (3, H, W)
        """
        z_prev = max(z - 1, 0)
        z_next = min(z + 1, N_SLICES - 1)

        img_prev, _    = self._load_and_preprocess(vol_id, z_prev)
        img_curr, mask = self._load_and_preprocess(vol_id, z)
        img_next, _    = self._load_and_preprocess(vol_id, z_next)

        image = np.concatenate([
            img_prev.transpose(2, 0, 1),
            img_curr.transpose(2, 0, 1),
            img_next.transpose(2, 0, 1),
        ], axis=0)

        mask = mask.transpose(2, 0, 1)
        return image, mask

    # ── Utilities ────────────────────────────────────────────────────────

    def get_volume_ids(self) -> list[int]:
        """Return the list of volume IDs in this dataset."""
        return list(self.volume_ids)

    def get_slice_info(self, idx: int) -> tuple[int, int]:
        """Return (volume_id, slice_idx) for a given sample index."""
        return self.samples[idx]

    def get_class_counts(self) -> dict[str, int]:
        """
        Count how many slices contain each tumor sub-region.
        Useful for understanding class distribution and sampler design.
        """
        counts = {"WT": 0, "TC": 0, "ET": 0}
        for vol_id, z in self.samples:
            path = _h5_path(self.data_dir, vol_id, z)
            _, mask = _load_h5(path)
            if mask[:, :, 0].sum() > 0:
                counts["WT"] += 1
            if mask[:, :, 1].sum() > 0:
                counts["TC"] += 1
            if mask[:, :, 2].sum() > 0:
                counts["ET"] += 1
        return counts
