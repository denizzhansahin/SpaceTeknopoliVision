"""
STV-AnisoStem: Multibranch Asymmetric Stem with Structural Re-parameterization,
Full Planlama 10 DSP Filters & Wavelet DWT 2.0.

Section 3.2 & Planlama 10:
Natively combines:
1. HomomorphicRetinexLayer (Multi-scale log illumination extraction)
2. PeronaMalikPDELayer (4-neighborhood edge-stopping shock & diffusion filter)
3. SpectralFFTGate (2D RFFT2 amplitude gating preserving 100% geometric phase)
4. OrthonormalHaarWaveletDownsample (Lossless DWT, H^T * H = I_4)
5. STVAnisoConv (4 parallel reparameterizable anisotropic paths)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from stv_net.modules.dsp_filters import (
    HomomorphicRetinexLayer,
    PeronaMalikPDELayer,
    SpectralFFTGate,
    OrthonormalHaarWaveletDownsample,
)


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Folds BatchNorm parameters (gamma, beta, running_mean, running_var) directly
    into Conv2d weight and bias tensors analytically.
    """
    with torch.no_grad():
        w = conv.weight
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


class STVAnisoConv(nn.Module):
    """
    Single Anisotropic Convolutional Block.
    Training mode: 4 parallel paths (3x3, 1x3, 3x1, 1x1) + BN.
    Inference mode: Single unified 3x3 Conv2d + Bias + SiLU.
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.is_fused = False

        # 4 Training branches
        # Branch 1: 3x3 Isotropic Conv
        self.conv3x3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn3x3 = nn.BatchNorm2d(out_channels)

        # Branch 2: 1x3 Horizontal Anisotropic Conv (captures horizontal veins & borders)
        self.conv1x3 = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 3), stride=stride, padding=(0, 1), bias=False)
        self.bn1x3 = nn.BatchNorm2d(out_channels)

        # Branch 3: 3x1 Vertical Anisotropic Conv (captures vertical stems & boundaries)
        self.conv3x1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 1), stride=stride, padding=(1, 0), bias=False)
        self.bn3x1 = nn.BatchNorm2d(out_channels)

        # Branch 4: 1x1 Pointwise Conv
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False)
        self.bn1x1 = nn.BatchNorm2d(out_channels)

        # Placeholder for fused convolution (initialized during fuse_reparam)
        self.fused_conv = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_fused and self.fused_conv is not None:
            return F.silu(self.fused_conv(x))
        
        y = (
            self.bn3x3(self.conv3x3(x)) +
            self.bn1x3(self.conv1x3(x)) +
            self.bn3x1(self.conv3x1(x)) +
            self.bn1x1(self.conv1x1(x))
        )
        return F.silu(y)

    def fuse_reparam(self):
        """
        Analytically fuses 4 parallel Conv+BN branches into a single 3x3 Conv2d layer.
        Guarantees max absolute error < 1e-5 relative to training forward pass.
        """
        if self.is_fused:
            return

        with torch.no_grad():
            w3x3, b3x3 = _fuse_conv_bn(self.conv3x3, self.bn3x3)
            w1x3, b1x3 = _fuse_conv_bn(self.conv1x3, self.bn1x3)
            w3x1, b3x1 = _fuse_conv_bn(self.conv3x1, self.bn3x1)
            w1x1, b1x1 = _fuse_conv_bn(self.conv1x1, self.bn1x1)

            # Zero-pad asymmetric kernels to 3x3
            w1x3_pad = F.pad(w1x3, [0, 0, 1, 1], value=0.0)
            w3x1_pad = F.pad(w3x1, [1, 1, 0, 0], value=0.0)
            w1x1_pad = F.pad(w1x1, [1, 1, 1, 1], value=0.0)

            # Algebraic sum
            w_fused = w3x3 + w1x3_pad + w3x1_pad + w1x1_pad
            b_fused = b3x3 + b1x3 + b3x1 + b1x1

            # Instantiate fused layer
            self.fused_conv = nn.Conv2d(
                self.in_channels,
                self.out_channels,
                kernel_size=3,
                stride=self.stride,
                padding=1,
                bias=True
            )
            self.fused_conv.weight.copy_(w_fused)
            self.fused_conv.bias.copy_(b_fused)

            # Cleanup training branches from memory
            self.conv3x3 = None
            self.bn3x3 = None
            self.conv1x3 = None
            self.bn1x3 = None
            self.conv3x1 = None
            self.bn3x1 = None
            self.conv1x1 = None
            self.bn1x1 = None

            self.is_fused = True


class STVAnisoStem(nn.Module):
    """
    Stage 1 Stem Module 2.0 of STV-Net.
    Transforms input [B, 3, H, W] -> S1 [B, C1, H/2, W/2] -> S2_0 [B, C2, H/4, W/4].
    
    By default (use_dsp=True, use_wavelet=True), integrates:
    1. HomomorphicRetinexLayer (Multi-scale log illumination extraction)
    2. PeronaMalikPDELayer (4-neighborhood edge-stopping shock & diffusion filter)
    3. SpectralFFTGate (2D RFFT2 amplitude gating preserving 100% geometric phase)
    4. OrthonormalHaarWaveletDownsample (Lossless DWT, H^T * H = I_4)
    5. STVAnisoConv (4 parallel reparameterizable anisotropic paths)
    """
    def __init__(
        self,
        in_channels: int = 3,
        c1: int = 16,
        c2: int = 32,
        use_wavelet: bool = True,
        use_dsp: bool = True
    ):
        super().__init__()
        self.use_wavelet = use_wavelet
        self.use_dsp = use_dsp

        # Planlama 10 DSP Filter Suite (Retinex + PDE + 2D FFT Gate)
        if self.use_dsp:
            self.retinex = HomomorphicRetinexLayer(scales=(7, 15, 31))
            self.pde = PeronaMalikPDELayer(num_steps=1, dt=0.15, kappa=0.08)
            self.fft_gate = SpectralFFTGate(channels=in_channels)
        else:
            self.retinex = None
            self.pde = None
            self.fft_gate = None

        # Planlama 10 Wavelet DWT Downsample & Anisotropic Convolution
        if self.use_wavelet:
            self.dwt = OrthonormalHaarWaveletDownsample(in_channels=in_channels)
            # DWT already downsamples spatial grid by 2, so block1 uses stride=1
            self.block1 = STVAnisoConv(in_channels * 4, c1, stride=1)
        else:
            self.dwt = None
            self.block1 = STVAnisoConv(in_channels, c1, stride=2)

        self.block2 = STVAnisoConv(c1, c2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x
        if self.use_dsp and self.retinex is not None:
            # Calibrated residual manifold: Retinex + PDE + 2D Spectral Gate
            u = u + 0.10 * (self.retinex(u) - u)
            u = u + 0.10 * (self.pde(u) - u)
            u = u + 0.10 * (self.fft_gate(u) - u)

        if self.use_wavelet and self.dwt is not None:
            # Orthonormal Haar DWT: [B, 3, H, W] -> [B, 12, H/2, W/2]
            s0 = self.dwt(u)
            s1 = self.block1(s0)
        else:
            s1 = self.block1(u)

        # S2_0 at H/4 x W/4
        s2_0 = self.block2(s1)
        return s2_0

    def fuse_for_inference(self):
        """Fuses all AnisoConv blocks in the stem for zero-latency inference."""
        self.block1.fuse_reparam()
        self.block2.fuse_reparam()
