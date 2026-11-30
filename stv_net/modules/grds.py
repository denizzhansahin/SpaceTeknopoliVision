"""
STV-ConvStage: Gated Reparameterized Depthwise-Separable (GRDS) Blocks and ECA.

Section 3.3: Multi-scale depthwise convolutions (7x7, 5x5, 3x3, identity)
fused into a single 7x7 depthwise kernel, combined with SiLU Gated Pointwise Conv
and dynamic Efficient Channel Attention (ECA).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple


def _fuse_dw_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    """Folds depthwise conv + bn."""
    with torch.no_grad():
        w = conv.weight # [C, 1, K, K]
        mean = bn.running_mean
        var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        eps = bn.eps

        std_inv = torch.rsqrt(var + eps)
        kappa = gamma * std_inv
        w_hat = w * kappa.reshape(-1, 1, 1, 1)
        b_hat = beta - mean * kappa
        return w_hat, b_hat


def _fuse_identity_bn(channels: int, bn: nn.BatchNorm2d, kernel_size: int = 7) -> Tuple[torch.Tensor, torch.Tensor]:
    """Creates a 7x7 Dirac delta identity kernel folded with its BN."""
    with torch.no_grad():
        w = torch.zeros(channels, 1, kernel_size, kernel_size, device=bn.weight.device, dtype=bn.weight.dtype)
        center = kernel_size // 2
        w[:, 0, center, center] = 1.0

        mean = bn.running_mean
        var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        eps = bn.eps

        std_inv = torch.rsqrt(var + eps)
        kappa = gamma * std_inv
        w_hat = w * kappa.reshape(-1, 1, 1, 1)
        b_hat = beta - mean * kappa
        return w_hat, b_hat


class ECALayer(nn.Module):
    """
    Efficient Channel Attention (ECA) with dynamically computed 1D kernel size.
    Equation: k = |(log2(C) + 1) / 2|_odd
    """
    def __init__(self, channels: int):
        super().__init__()
        k = int((math.log2(max(1, channels)) + 1.0) / 2.0)
        if k % 2 == 0:
            k += 1
        k = max(3, k)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> Global Average Pooling [B, 1, C]
        gap = x.mean(dim=(2, 3), keepdim=False).unsqueeze(1)
        attn = torch.sigmoid(self.conv(gap)).transpose(1, 2).unsqueeze(-1) # [B, C, 1, 1]
        return x * attn


class GRDSBlock(nn.Module):
    """
    Gated Reparameterized Depthwise-Separable (GRDS) Block.
    Training mode: Concentric 7x7, 5x5, 3x3 depthwise convs + Identity BN.
    Inference mode: Single fused 7x7 depthwise conv.
    """
    def __init__(self, channels: int, expansion: float = 2.0):
        super().__init__()
        self.channels = channels
        self.hidden_c = int(channels * expansion)
        self.is_fused = False

        # Multi-scale Depthwise branches (groups = channels)
        self.dw7x7 = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False)
        self.bn7 = nn.BatchNorm2d(channels)

        self.dw5x5 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
        self.bn5 = nn.BatchNorm2d(channels)

        self.dw3x3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)

        self.bn_id = nn.BatchNorm2d(channels)

        # Fused depthwise conv placeholder
        self.dw_fused = None

        # Element-wise SiLU Gated Pointwise Conv: projects C -> 2 * hidden_c
        self.pw_gate_val = nn.Conv2d(channels, 2 * self.hidden_c, kernel_size=1, bias=True)
        self.pw_proj = nn.Conv2d(self.hidden_c, channels, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm2d(channels)
        self.is_pw_fused = False

        # ECA Channel Attention
        self.eca = ECALayer(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_fused and self.dw_fused is not None:
            u = self.dw_fused(x)
        else:
            u = (
                self.bn7(self.dw7x7(x)) +
                self.bn5(self.dw5x5(x)) +
                self.bn3(self.dw3x3(x)) +
                self.bn_id(x)
            )

        # SiLU-GLU Gating: [B, 2*hidden_c, H, W] -> split into Gate and Value
        gv = self.pw_gate_val(u).chunk(2, dim=1)
        h = F.silu(gv[0]) * gv[1]
        y = self.pw_proj(h)
        if not self.is_pw_fused and self.bn_pw is not None:
            y = self.bn_pw(y)

        # Channel Attention and Residual
        y = self.eca(y)
        return x + y

    def fuse_reparam(self, fuse_bn: bool = True):
        """Fuses 7x7, 5x5, 3x3 depthwise convs and identity BN into a single 7x7 depthwise conv,
        and optionally folds pw_proj + bn_pw into a single biased 1x1 conv."""
        if not self.is_fused:
            with torch.no_grad():
                w7, b7 = _fuse_dw_conv_bn(self.dw7x7, self.bn7)
                w5, b5 = _fuse_dw_conv_bn(self.dw5x5, self.bn5)
                w3, b3 = _fuse_dw_conv_bn(self.dw3x3, self.bn3)
                wid, bid = _fuse_identity_bn(self.channels, self.bn_id, kernel_size=7)

                # Zero-pad 5x5 and 3x3 to 7x7
                w5_pad = F.pad(w5, [1, 1, 1, 1], value=0.0)
                w3_pad = F.pad(w3, [2, 2, 2, 2], value=0.0)

                w_fused = w7 + w5_pad + w3_pad + wid
                b_fused = b7 + b5 + b3 + bid

                self.dw_fused = nn.Conv2d(
                    self.channels,
                    self.channels,
                    kernel_size=7,
                    padding=3,
                    groups=self.channels,
                    bias=True
                ).to(device=w_fused.device, dtype=w_fused.dtype)
                self.dw_fused.weight.copy_(w_fused)
                self.dw_fused.bias.copy_(b_fused)

                # Cleanup
                self.dw7x7 = None
                self.bn7 = None
                self.dw5x5 = None
                self.bn5 = None
                self.dw3x3 = None
                self.bn3 = None
                self.bn_id = None

                self.is_fused = True

        if fuse_bn and not self.is_pw_fused and self.bn_pw is not None:
            with torch.no_grad():
                w_pw, b_pw = _fuse_dw_conv_bn(self.pw_proj, self.bn_pw)
                fused_pw = nn.Conv2d(
                    self.hidden_c, self.channels, kernel_size=1, bias=True
                ).to(device=w_pw.device, dtype=w_pw.dtype)
                fused_pw.weight.copy_(w_pw)
                fused_pw.bias.copy_(b_pw)
                self.pw_proj = fused_pw
                self.bn_pw = None
                self.is_pw_fused = True


class STVDownsample(nn.Module):
    """2x Downsampling module with 3x3 Conv stride 2 and BatchNorm (fusable for inference)."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.is_fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if not self.is_fused and self.bn is not None:
            y = self.bn(y)
        return F.silu(y)

    def fuse_reparam(self):
        if self.is_fused or self.bn is None:
            return
        with torch.no_grad():
            w_f, b_f = _fuse_dw_conv_bn(self.conv, self.bn)
            fused_conv = nn.Conv2d(
                self.in_channels, self.out_channels, kernel_size=3, stride=2, padding=1, bias=True
            ).to(device=w_f.device, dtype=w_f.dtype)
            fused_conv.weight.copy_(w_f)
            fused_conv.bias.copy_(b_f)
            self.conv = fused_conv
            self.bn = None
            self.is_fused = True
