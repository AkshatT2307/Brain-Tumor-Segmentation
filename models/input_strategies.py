"""
Three thin wrapper classes (Baseline2D, Triplanar, ZStack) that each
instantiate mednext_2d.py with the right in_channels and handle the
specific slice-extraction logic.
"""

from models.mednext_2d import create_mednext_2d


class Baseline2DStrategy:
    """
    Strategy 1 — Single axial slice, 4 modality channels.
    Input tensor shape: (B, 4, H, W)
    """
    IN_CHANNELS = 4
    NAME = "baseline_2d"

    @staticmethod
    def build_model(n_classes=4, model_id="B", kernel_size=3, ds=False):
        return create_mednext_2d(
            in_ch=4, n_classes=n_classes, model_id=model_id,
            kernel_size=kernel_size, deep_supervision=ds,
        )


class TriplanarStrategy:
    """
    Strategy 2 — Axial + coronal + sagittal, 4 modalities each = 12 channels.
    Input tensor shape: (B, 12, H, W)
    """
    IN_CHANNELS = 12
    NAME = "triplanar"

    @staticmethod
    def build_model(n_classes=4, model_id="B", kernel_size=3, ds=False):
        return create_mednext_2d(
            in_ch=12, n_classes=n_classes, model_id=model_id,
            kernel_size=kernel_size, deep_supervision=ds,
        )


class ZStackStrategy:
    """
    Strategy 3 — z-1, z, z+1 axial slices, 4 modalities each = 12 channels.
    Input tensor shape: (B, 12, H, W)
    """
    IN_CHANNELS = 12
    NAME = "zstack"

    @staticmethod
    def build_model(n_classes=4, model_id="B", kernel_size=3, ds=False):
        return create_mednext_2d(
            in_ch=12, n_classes=n_classes, model_id=model_id,
            kernel_size=kernel_size, deep_supervision=ds,
        )


STRATEGIES = {
    "baseline_2d": Baseline2DStrategy,
    "triplanar":   TriplanarStrategy,
    "zstack":      ZStackStrategy,
}


def build_model_for_strategy(strategy_name, n_classes=4, model_id="B",
                             kernel_size=3, ds=False):
    """
    Factory function: given a strategy name, build the correct MedNeXt2D model.

    Args:
        strategy_name: 'baseline_2d', 'triplanar', or 'zstack'
        n_classes:     output segmentation classes
        model_id:      'S', 'B', 'M', or 'L'
        kernel_size:   depthwise conv kernel size
        ds:            deep supervision flag
    """
    return STRATEGIES[strategy_name].build_model(
        n_classes=n_classes, model_id=model_id,
        kernel_size=kernel_size, ds=ds,
    )
