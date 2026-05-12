"""
MedNeXt building blocks (2D only): large-kernel depthwise conv, inverted
bottleneck block, upsampling block.

Adapted from the official MedNeXt repository (Roy et al., MICCAI 2023),
hardcoded for 2D operation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    """LayerNorm supporting channels_first format for 2D feature maps."""

    def __init__(self, normalized_shape, eps=1e-5,
                 data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x, dummy_tensor=None):
        if self.data_format == "channels_last":
            return F.layer_norm(
                x, self.normalized_shape, self.weight, self.bias, self.eps
            )
        else:
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class MedNeXtBlock(nn.Module):
    """
    Inverted bottleneck block with large-kernel depthwise convolution.
    DepthWise Conv -> Norm -> 1x1 Expand -> GELU -> (GRN) -> 1x1 Compress -> res
    """

    def __init__(self, in_channels, out_channels, exp_r=4, kernel_size=7,
                 do_res=True, norm_type="group", n_groups=None, grn=False):
        super().__init__()
        self.do_res = do_res

        self.conv1 = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=1, padding=kernel_size // 2,
            groups=in_channels if n_groups is None else n_groups,
        )

        if norm_type == "group":
            self.norm = nn.GroupNorm(num_groups=in_channels,
                                    num_channels=in_channels)
        elif norm_type == "layer":
            self.norm = LayerNorm(normalized_shape=in_channels,
                                 data_format="channels_first")

        self.conv2 = nn.Conv2d(in_channels, exp_r * in_channels,
                               kernel_size=1, stride=1, padding=0)
        self.act = nn.GELU()
        self.conv3 = nn.Conv2d(exp_r * in_channels, out_channels,
                               kernel_size=1, stride=1, padding=0)

        self.grn = grn
        if grn:
            self.grn_beta = nn.Parameter(
                torch.zeros(1, exp_r * in_channels, 1, 1), requires_grad=True)
            self.grn_gamma = nn.Parameter(
                torch.zeros(1, exp_r * in_channels, 1, 1), requires_grad=True)

    def forward(self, x, dummy_tensor=None):
        x1 = self.conv1(x)
        x1 = self.act(self.conv2(self.norm(x1)))
        if self.grn:
            gx = torch.norm(x1, p=2, dim=(-2, -1), keepdim=True)
            nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
            x1 = self.grn_gamma * (x1 * nx) + self.grn_beta + x1
        x1 = self.conv3(x1)
        if self.do_res:
            x1 = x + x1
        return x1


class MedNeXtDownBlock(MedNeXtBlock):
    """Stride-2 depthwise conv for spatial downsampling (halves H,W)."""

    def __init__(self, in_channels, out_channels, exp_r=4, kernel_size=7,
                 do_res=False, norm_type="group", grn=False):
        super().__init__(in_channels, out_channels, exp_r, kernel_size,
                         do_res=False, norm_type=norm_type, grn=grn)
        self.resample_do_res = do_res
        if do_res:
            self.res_conv = nn.Conv2d(in_channels, out_channels,
                                      kernel_size=1, stride=2)
        self.conv1 = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=2, padding=kernel_size // 2, groups=in_channels,
        )

    def forward(self, x, dummy_tensor=None):
        x1 = super().forward(x)
        if self.resample_do_res:
            x1 = x1 + self.res_conv(x)
        return x1


class MedNeXtUpBlock(MedNeXtBlock):
    """Stride-2 transposed conv for spatial upsampling (doubles H,W)."""

    def __init__(self, in_channels, out_channels, exp_r=4, kernel_size=7,
                 do_res=False, norm_type="group", grn=False):
        super().__init__(in_channels, out_channels, exp_r, kernel_size,
                         do_res=False, norm_type=norm_type, grn=grn)
        self.resample_do_res = do_res
        if do_res:
            self.res_conv = nn.ConvTranspose2d(in_channels, out_channels,
                                               kernel_size=1, stride=2)
        self.conv1 = nn.ConvTranspose2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=2, padding=kernel_size // 2, groups=in_channels,
        )

    def forward(self, x, dummy_tensor=None):
        x1 = super().forward(x)
        x1 = F.pad(x1, (1, 0, 1, 0))
        if self.resample_do_res:
            res = self.res_conv(x)
            res = F.pad(res, (1, 0, 1, 0))
            x1 = x1 + res
        return x1


class OutBlock(nn.Module):
    """1x1 conv projecting decoder features to class logits."""

    def __init__(self, in_channels, n_classes):
        super().__init__()
        self.conv_out = nn.ConvTranspose2d(in_channels, n_classes,
                                           kernel_size=1)

    def forward(self, x, dummy_tensor=None):
        return self.conv_out(x)
