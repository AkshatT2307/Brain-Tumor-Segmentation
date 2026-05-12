"""
Full 2D MedNeXt U-Net: encoder-decoder with skip connections.

This is the shared backbone used by all three input strategies — only the
first conv layer changes (4 vs 12 input channels). Supports deep
supervision and gradient checkpointing.

Adapted from the official MedNeXt repository (Roy et al., MICCAI 2023).
"""

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint

from models.blocks import MedNeXtBlock, MedNeXtDownBlock, MedNeXtUpBlock, OutBlock


class MedNeXt2D(nn.Module):
    """
    2D MedNeXt U-Net with 5 encoder stages, bottleneck, and 5 decoder stages.

    Args:
        in_channels:    number of input channels (4 for baseline, 12 for triplanar/zstack)
        n_channels:     base feature count (doubled at each encoder stage)
        n_classes:      number of output segmentation classes
        exp_r:          expansion ratio(s) for inverted bottleneck blocks
        kernel_size:    depthwise conv kernel size
        deep_supervision: if True, attach auxiliary heads at each decoder stage
        do_res:         residual connections inside MedNeXt blocks
        do_res_up_down: residual connections on down/up sampling blocks
        checkpoint_style: None or 'outside_block' for gradient checkpointing
        block_counts:   number of blocks at each stage [enc0..enc3, bottleneck, dec3..dec0]
        norm_type:      'group' or 'layer'
        grn:            Global Response Normalization
    """

    def __init__(self,
                 in_channels: int,
                 n_channels: int,
                 n_classes: int,
                 exp_r: int | list = 4,
                 kernel_size: int = 7,
                 enc_kernel_size: int = None,
                 dec_kernel_size: int = None,
                 deep_supervision: bool = False,
                 do_res: bool = False,
                 do_res_up_down: bool = False,
                 checkpoint_style: str = None,
                 block_counts: list = None,
                 norm_type: str = "group",
                 grn: bool = False):
        super().__init__()

        if block_counts is None:
            block_counts = [2, 2, 2, 2, 2, 2, 2, 2, 2]

        self.do_ds = deep_supervision
        assert checkpoint_style in [None, "outside_block"]
        self.outside_block_checkpointing = (checkpoint_style == "outside_block")

        if kernel_size is not None:
            enc_kernel_size = kernel_size
            dec_kernel_size = kernel_size

        if isinstance(exp_r, int):
            exp_r = [exp_r] * len(block_counts)

        # ── Stem ─────────────────────────────────────────────────────
        self.stem = nn.Conv2d(in_channels, n_channels, kernel_size=1)

        # ── Encoder ──────────────────────────────────────────────────
        self.enc_block_0 = nn.Sequential(*[
            MedNeXtBlock(n_channels, n_channels, exp_r=exp_r[0],
                         kernel_size=enc_kernel_size, do_res=do_res,
                         norm_type=norm_type, grn=grn)
            for _ in range(block_counts[0])
        ])
        self.down_0 = MedNeXtDownBlock(
            n_channels, 2 * n_channels, exp_r=exp_r[1],
            kernel_size=enc_kernel_size, do_res=do_res_up_down,
            norm_type=norm_type,
        )

        self.enc_block_1 = nn.Sequential(*[
            MedNeXtBlock(2 * n_channels, 2 * n_channels, exp_r=exp_r[1],
                         kernel_size=enc_kernel_size, do_res=do_res,
                         norm_type=norm_type, grn=grn)
            for _ in range(block_counts[1])
        ])
        self.down_1 = MedNeXtDownBlock(
            2 * n_channels, 4 * n_channels, exp_r=exp_r[2],
            kernel_size=enc_kernel_size, do_res=do_res_up_down,
            norm_type=norm_type, grn=grn,
        )

        self.enc_block_2 = nn.Sequential(*[
            MedNeXtBlock(4 * n_channels, 4 * n_channels, exp_r=exp_r[2],
                         kernel_size=enc_kernel_size, do_res=do_res,
                         norm_type=norm_type, grn=grn)
            for _ in range(block_counts[2])
        ])
        self.down_2 = MedNeXtDownBlock(
            4 * n_channels, 8 * n_channels, exp_r=exp_r[3],
            kernel_size=enc_kernel_size, do_res=do_res_up_down,
            norm_type=norm_type, grn=grn,
        )

        self.enc_block_3 = nn.Sequential(*[
            MedNeXtBlock(8 * n_channels, 8 * n_channels, exp_r=exp_r[3],
                         kernel_size=enc_kernel_size, do_res=do_res,
                         norm_type=norm_type, grn=grn)
            for _ in range(block_counts[3])
        ])
        self.down_3 = MedNeXtDownBlock(
            8 * n_channels, 16 * n_channels, exp_r=exp_r[4],
            kernel_size=enc_kernel_size, do_res=do_res_up_down,
            norm_type=norm_type, grn=grn,
        )

        # ── Bottleneck ───────────────────────────────────────────────
        self.bottleneck = nn.Sequential(*[
            MedNeXtBlock(16 * n_channels, 16 * n_channels, exp_r=exp_r[4],
                         kernel_size=dec_kernel_size, do_res=do_res,
                         norm_type=norm_type, grn=grn)
            for _ in range(block_counts[4])
        ])

        # ── Decoder ──────────────────────────────────────────────────
        self.up_3 = MedNeXtUpBlock(
            16 * n_channels, 8 * n_channels, exp_r=exp_r[5],
            kernel_size=dec_kernel_size, do_res=do_res_up_down,
            norm_type=norm_type, grn=grn,
        )
        self.dec_block_3 = nn.Sequential(*[
            MedNeXtBlock(8 * n_channels, 8 * n_channels, exp_r=exp_r[5],
                         kernel_size=dec_kernel_size, do_res=do_res,
                         norm_type=norm_type, grn=grn)
            for _ in range(block_counts[5])
        ])

        self.up_2 = MedNeXtUpBlock(
            8 * n_channels, 4 * n_channels, exp_r=exp_r[6],
            kernel_size=dec_kernel_size, do_res=do_res_up_down,
            norm_type=norm_type, grn=grn,
        )
        self.dec_block_2 = nn.Sequential(*[
            MedNeXtBlock(4 * n_channels, 4 * n_channels, exp_r=exp_r[6],
                         kernel_size=dec_kernel_size, do_res=do_res,
                         norm_type=norm_type, grn=grn)
            for _ in range(block_counts[6])
        ])

        self.up_1 = MedNeXtUpBlock(
            4 * n_channels, 2 * n_channels, exp_r=exp_r[7],
            kernel_size=dec_kernel_size, do_res=do_res_up_down,
            norm_type=norm_type, grn=grn,
        )
        self.dec_block_1 = nn.Sequential(*[
            MedNeXtBlock(2 * n_channels, 2 * n_channels, exp_r=exp_r[7],
                         kernel_size=dec_kernel_size, do_res=do_res,
                         norm_type=norm_type, grn=grn)
            for _ in range(block_counts[7])
        ])

        self.up_0 = MedNeXtUpBlock(
            2 * n_channels, n_channels, exp_r=exp_r[8],
            kernel_size=dec_kernel_size, do_res=do_res_up_down,
            norm_type=norm_type, grn=grn,
        )
        self.dec_block_0 = nn.Sequential(*[
            MedNeXtBlock(n_channels, n_channels, exp_r=exp_r[8],
                         kernel_size=dec_kernel_size, do_res=do_res,
                         norm_type=norm_type, grn=grn)
            for _ in range(block_counts[8])
        ])

        # ── Output heads ─────────────────────────────────────────────
        self.out_0 = OutBlock(n_channels, n_classes)

        # Dummy tensor for gradient checkpointing workaround
        self.dummy_tensor = nn.Parameter(torch.tensor([1.0]),
                                         requires_grad=True)

        if deep_supervision:
            self.out_1 = OutBlock(2 * n_channels, n_classes)
            self.out_2 = OutBlock(4 * n_channels, n_classes)
            self.out_3 = OutBlock(8 * n_channels, n_classes)
            self.out_4 = OutBlock(16 * n_channels, n_classes)

        self.block_counts = block_counts

    # ── Checkpointing helper ─────────────────────────────────────────

    def iterative_checkpoint(self, sequential_block, x):
        for layer in sequential_block:
            x = checkpoint.checkpoint(layer, x, self.dummy_tensor,
                                      use_reentrant=False)
        return x

    # ── Forward ──────────────────────────────────────────────────────

    def forward(self, x):
        x = self.stem(x)

        if self.outside_block_checkpointing:
            x_res_0 = self.iterative_checkpoint(self.enc_block_0, x)
            x = checkpoint.checkpoint(self.down_0, x_res_0,
                                      self.dummy_tensor, use_reentrant=False)
            x_res_1 = self.iterative_checkpoint(self.enc_block_1, x)
            x = checkpoint.checkpoint(self.down_1, x_res_1,
                                      self.dummy_tensor, use_reentrant=False)
            x_res_2 = self.iterative_checkpoint(self.enc_block_2, x)
            x = checkpoint.checkpoint(self.down_2, x_res_2,
                                      self.dummy_tensor, use_reentrant=False)
            x_res_3 = self.iterative_checkpoint(self.enc_block_3, x)
            x = checkpoint.checkpoint(self.down_3, x_res_3,
                                      self.dummy_tensor, use_reentrant=False)

            x = self.iterative_checkpoint(self.bottleneck, x)
            if self.do_ds:
                x_ds_4 = checkpoint.checkpoint(self.out_4, x,
                                               self.dummy_tensor,
                                               use_reentrant=False)

            x_up_3 = checkpoint.checkpoint(self.up_3, x, self.dummy_tensor,
                                           use_reentrant=False)
            x = self.iterative_checkpoint(self.dec_block_3, x_res_3 + x_up_3)
            if self.do_ds:
                x_ds_3 = checkpoint.checkpoint(self.out_3, x,
                                               self.dummy_tensor,
                                               use_reentrant=False)
            del x_res_3, x_up_3

            x_up_2 = checkpoint.checkpoint(self.up_2, x, self.dummy_tensor,
                                           use_reentrant=False)
            x = self.iterative_checkpoint(self.dec_block_2, x_res_2 + x_up_2)
            if self.do_ds:
                x_ds_2 = checkpoint.checkpoint(self.out_2, x,
                                               self.dummy_tensor,
                                               use_reentrant=False)
            del x_res_2, x_up_2

            x_up_1 = checkpoint.checkpoint(self.up_1, x, self.dummy_tensor,
                                           use_reentrant=False)
            x = self.iterative_checkpoint(self.dec_block_1, x_res_1 + x_up_1)
            if self.do_ds:
                x_ds_1 = checkpoint.checkpoint(self.out_1, x,
                                               self.dummy_tensor,
                                               use_reentrant=False)
            del x_res_1, x_up_1

            x_up_0 = checkpoint.checkpoint(self.up_0, x, self.dummy_tensor,
                                           use_reentrant=False)
            x = self.iterative_checkpoint(self.dec_block_0, x_res_0 + x_up_0)
            del x_res_0, x_up_0

            x = checkpoint.checkpoint(self.out_0, x, self.dummy_tensor,
                                      use_reentrant=False)
        else:
            # Standard forward (no checkpointing)
            x_res_0 = self.enc_block_0(x)
            x = self.down_0(x_res_0)
            x_res_1 = self.enc_block_1(x)
            x = self.down_1(x_res_1)
            x_res_2 = self.enc_block_2(x)
            x = self.down_2(x_res_2)
            x_res_3 = self.enc_block_3(x)
            x = self.down_3(x_res_3)

            x = self.bottleneck(x)
            if self.do_ds:
                x_ds_4 = self.out_4(x)

            x_up_3 = self.up_3(x)
            x = self.dec_block_3(x_res_3 + x_up_3)
            if self.do_ds:
                x_ds_3 = self.out_3(x)
            del x_res_3, x_up_3

            x_up_2 = self.up_2(x)
            x = self.dec_block_2(x_res_2 + x_up_2)
            if self.do_ds:
                x_ds_2 = self.out_2(x)
            del x_res_2, x_up_2

            x_up_1 = self.up_1(x)
            x = self.dec_block_1(x_res_1 + x_up_1)
            if self.do_ds:
                x_ds_1 = self.out_1(x)
            del x_res_1, x_up_1

            x_up_0 = self.up_0(x)
            x = self.dec_block_0(x_res_0 + x_up_0)
            del x_res_0, x_up_0

            x = self.out_0(x)

        if self.do_ds:
            return [x, x_ds_1, x_ds_2, x_ds_3, x_ds_4]
        return x


# ── Factory functions ────────────────────────────────────────────────────

def create_mednext2d_small(in_ch, n_classes, kernel_size=3, ds=False):
    return MedNeXt2D(
        in_channels=in_ch, n_channels=32, n_classes=n_classes,
        exp_r=2, kernel_size=kernel_size, deep_supervision=ds,
        do_res=True, do_res_up_down=True,
        block_counts=[2, 2, 2, 2, 2, 2, 2, 2, 2],
    )


def create_mednext2d_base(in_ch, n_classes, kernel_size=3, ds=False):
    return MedNeXt2D(
        in_channels=in_ch, n_channels=32, n_classes=n_classes,
        exp_r=[2, 3, 4, 4, 4, 4, 4, 3, 2], kernel_size=kernel_size,
        deep_supervision=ds, do_res=True, do_res_up_down=True,
        block_counts=[2, 2, 2, 2, 2, 2, 2, 2, 2],
    )


def create_mednext2d_medium(in_ch, n_classes, kernel_size=3, ds=False):
    return MedNeXt2D(
        in_channels=in_ch, n_channels=32, n_classes=n_classes,
        exp_r=[2, 3, 4, 4, 4, 4, 4, 3, 2], kernel_size=kernel_size,
        deep_supervision=ds, do_res=True, do_res_up_down=True,
        block_counts=[3, 4, 4, 4, 4, 4, 4, 4, 3],
        checkpoint_style="outside_block",
    )


def create_mednext2d_large(in_ch, n_classes, kernel_size=3, ds=False):
    return MedNeXt2D(
        in_channels=in_ch, n_channels=32, n_classes=n_classes,
        exp_r=[3, 4, 8, 8, 8, 8, 8, 4, 3], kernel_size=kernel_size,
        deep_supervision=ds, do_res=True, do_res_up_down=True,
        block_counts=[3, 4, 8, 8, 8, 8, 8, 4, 3],
        checkpoint_style="outside_block",
    )


def create_mednext_2d(in_ch, n_classes, model_id="B", kernel_size=3,
                      deep_supervision=False):
    """
    Factory to create a 2D MedNeXt of a given size.

    Args:
        in_ch:            input channels (4 for baseline, 12 for triplanar/zstack)
        n_classes:        output segmentation classes
        model_id:         'S', 'B', 'M', or 'L'
        kernel_size:      depthwise conv kernel size
        deep_supervision: attach auxiliary decoder heads
    """
    factory = {
        "S": create_mednext2d_small,
        "B": create_mednext2d_base,
        "M": create_mednext2d_medium,
        "L": create_mednext2d_large,
    }
    return factory[model_id](in_ch, n_classes, kernel_size, deep_supervision)
