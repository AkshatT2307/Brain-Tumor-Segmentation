"""
Biased slice sampler for BraTS training.

50% of training slices are sampled from volumes where the ground truth
ROI is non-empty, centered on the tumor region, to ensure ET is seen
frequently during training.

Reference: Project proposal Section 5.1, item 7.
"""

import numpy as np
import h5py
import os
from torch.utils.data import Sampler


class BiasedSliceSampler(Sampler):
    """
    Oversamples slices that contain tumor (especially ET) voxels.

    Scans all h5 files at init to identify which slices contain each
    tumor sub-region. During sampling, 50% of indices are drawn from
    tumor-positive slices and 50% from the full dataset uniformly.

    Args:
        data_dir:      path to h5 slice directory.
        volume_ids:    list of volume IDs to include.
        n_slices:      number of slices per volume (default 155).
        tumor_ratio:   fraction of batch drawn from tumor-positive slices.
        region_channel: mask channel index to check for tumor presence
                        (0=WT, 1=TC, 2=ET). Default 2 (ET).
        epoch_length:  number of samples per epoch (default = dataset size).
        seed:          random seed for reproducibility.
    """

    def __init__(self, data_dir, volume_ids, n_slices=155,
                 tumor_ratio=0.5, region_channel=2,
                 epoch_length=None, seed=42):
        super().__init__(data_dir)
        self.data_dir = data_dir
        self.volume_ids = sorted(volume_ids)
        self.n_slices = n_slices
        self.tumor_ratio = tumor_ratio
        self.region_channel = region_channel
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        # Build index maps
        self.all_indices = []
        self.positive_indices = []
        self._scan_slices()

        self.epoch_length = epoch_length or len(self.all_indices)

    def _scan_slices(self):
        """Scan all h5 files and classify slices as tumor+ or tumor-."""
        for vol_id in self.volume_ids:
            for z in range(self.n_slices):
                idx = (vol_id, z)
                self.all_indices.append(idx)

                fname = f"volume_{vol_id}_slice_{z}.h5"
                fpath = os.path.join(self.data_dir, fname)
                if os.path.exists(fpath):
                    try:
                        with h5py.File(fpath, "r") as f:
                            mask = f["mask"][:]  # (H, W, C)
                            if mask[:, :, self.region_channel].sum() > 0:
                                self.positive_indices.append(idx)
                    except Exception:
                        pass

        # Create flat index arrays for fast sampling
        self._all_flat = list(range(len(self.all_indices)))
        self._pos_flat = [
            i for i, idx in enumerate(self.all_indices)
            if idx in set(self.positive_indices)
        ]

        if len(self._pos_flat) == 0:
            self._pos_flat = self._all_flat

    def __iter__(self):
        """Yield indices with biased sampling toward tumor-positive slices."""
        n_positive = int(self.epoch_length * self.tumor_ratio)
        n_uniform = self.epoch_length - n_positive

        # Sample from positive slices
        pos_samples = self.rng.choice(
            self._pos_flat, size=n_positive, replace=True
        ).tolist()

        # Sample uniformly from all slices
        uni_samples = self.rng.choice(
            self._all_flat, size=n_uniform, replace=True
        ).tolist()

        # Combine and shuffle
        combined = pos_samples + uni_samples
        self.rng.shuffle(combined)

        return iter(combined)

    def __len__(self):
        return self.epoch_length

    def get_statistics(self):
        """Return sampling statistics for logging."""
        return {
            "total_slices": len(self.all_indices),
            "positive_slices": len(self.positive_indices),
            "positive_ratio": len(self.positive_indices) / max(len(self.all_indices), 1),
            "tumor_ratio": self.tumor_ratio,
            "epoch_length": self.epoch_length,
            "region_channel": self.region_channel,
        }
