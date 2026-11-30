"""
SpaceTeknopoliVision - Digital Signal Processing (DSP) & Wavelet Manifold.
Planlama Bölüm 10 Specification:
1. HomomorphicRetinexLayer: Log-domain separable multi-scale illumination extraction.
2. PeronaMalikPDELayer: Differentiable 4-neighborhood edge-stopping diffusion / shock filter.
3. SpectralFFTGate: 2D RFFT2 amplitude gating preserving 100% geometric phase.
4. OrthonormalHaarWaveletDownsample: Lossless DWT preserving high-frequency edge energy.
5. STVDifferentialWaveletStem: End-to-end differentiable neural stem.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class HomomorphicRetinexLayer(nn.Module):
    """
    Multi-Scale Homomorphic Log-Retinex Layer.
    Uses separable 1D Gaussian kernels to isolate the low-frequency illumination manifold L(x, y),
    then subtracts it in the logarithmic domain:
    R(x, y) = ln(I(x, y) + eps) - ln(L(x, y) + eps)
    """
    def __init__(self, scales: Tuple[int, ...] = (7, 15, 31), eps: float = 1e-4):
        super().__init__()
        self.scales = scales
        self.eps = eps
        # Learnable scale weights (Softmax guarantees convex combination sum(w) = 1)
        self.scale_weights = nn.Parameter(torch.ones(len(scales)) / len(scales))

        # Register non-trainable 1D Gaussian kernel buffers
        for idx, ksize in enumerate(scales):
            sigma = ksize / 3.0
            coords = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
            g_1d = torch.exp(-(coords ** 2) / (2.0 * (sigma ** 2) + 1e-8))
            g_1d = g_1d / g_1d.sum()
            self.register_buffer(f"gauss_1d_{idx}", g_1d.view(1, 1, -1))

    def _separable_gaussian_blur(self, x: torch.Tensor, scale_idx: int, ksize: int) -> torch.Tensor:
        B, C, H, W = x.shape
        g_1d = getattr(self, f"gauss_1d_{scale_idx}")
        pad = ksize // 2

        # Horizontal 1D conv: [C, 1, 1, K]
        k_horiz = g_1d.view(1, 1, 1, ksize).expand(C, 1, 1, ksize)
        x_h = F.pad(x, (pad, pad, 0, 0), mode="reflect")
        out_h = F.conv2d(x_h, k_horiz, groups=C)

        # Vertical 1D conv: [C, 1, K, 1]
        k_vert = g_1d.view(1, 1, ksize, 1).expand(C, 1, ksize, 1)
        x_v = F.pad(out_h, (0, 0, pad, pad), mode="reflect")
        out_v = F.conv2d(x_v, k_vert, groups=C)
        return out_v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x is in [0, 1]
        x_clamped = torch.clamp(x, min=self.eps)
        log_i = torch.log(x_clamped)
        weights = F.softmax(self.scale_weights, dim=0)

        msr_out = torch.zeros_like(x)
        for idx, ksize in enumerate(self.scales):
            illum = self._separable_gaussian_blur(x_clamped, idx, ksize)
            log_l = torch.log(torch.clamp(illum, min=self.eps))
            msr_out = msr_out + weights[idx] * (log_i - log_l)

        # Canonical normalization into [0, 1]
        mean = msr_out.mean(dim=(-2, -1), keepdim=True)
        std = msr_out.std(dim=(-2, -1), keepdim=True) + 1e-6
        normalized = torch.sigmoid((msr_out - mean) / (2.0 * std))
        return normalized


class PeronaMalikPDELayer(nn.Module):
    """
    Differentiable 4-Neighborhood Perona-Malik Anisotropic Diffusion Layer.
    Acts as a shock filter on object edges (|grad| > kappa) and smooths flat noise (|grad| < kappa).
    """
    def __init__(self, num_steps: int = 2, dt: float = 0.15, kappa: float = 0.08):
        super().__init__()
        self.num_steps = num_steps
        self.dt = dt
        self.kappa = nn.Parameter(torch.tensor(kappa, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x
        inv_k2 = 1.0 / (torch.clamp(self.kappa, min=0.01) ** 2)

        for _ in range(self.num_steps):
            u_pad = F.pad(u, (1, 1, 1, 1), mode="replicate")
            dn = u_pad[:, :, :-2, 1:-1] - u
            ds = u_pad[:, :, 2:, 1:-1] - u
            dw = u_pad[:, :, 1:-1, :-2] - u
            de = u_pad[:, :, 1:-1, 2:] - u

            cn = 1.0 / (1.0 + (dn * dn) * inv_k2)
            cs = 1.0 / (1.0 + (ds * ds) * inv_k2)
            cw = 1.0 / (1.0 + (dw * dw) * inv_k2)
            ce = 1.0 / (1.0 + (de * de) * inv_k2)

            flux = (cn * dn) + (cs * ds) + (cw * dw) + (ce * de)
            u = u + self.dt * flux

        return u


class SpectralFFTGate(nn.Module):
    """
    2D Real Fast Fourier Transform (RFFT2) Spectral Gating Layer.
    Preserves 100% of geometric phase (object boundaries) while dynamically modulating
    frequency amplitudes to filter out atmospheric noise and lens flare.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.amp_gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        # Near-identity initialization to preserve smooth signal flow at start of training
        nn.init.zeros_(self.amp_gate[0].weight)
        nn.init.constant_(self.amp_gate[0].bias, 2.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # FP32 RFFT2: output shape [B, C, H, W // 2 + 1]
        fft_x = torch.fft.rfft2(x.float(), norm="ortho")
        amplitude = torch.abs(fft_x)
        phase = torch.angle(fft_x)

        # Modulate amplitude via 1x1 conv gate
        gated_amp = amplitude * self.amp_gate(amplitude)

        # Polar to Cartesian conversion
        real_part = gated_amp * torch.cos(phase)
        imag_part = gated_amp * torch.sin(phase)
        fft_filtered = torch.complex(real_part, imag_part)

        # Inverse RFFT2 back to spatial domain
        x_rec = torch.fft.irfft2(fft_filtered, s=(H, W), norm="ortho")
        return x_rec.to(x.dtype)


class OrthonormalHaarWaveletDownsample(nn.Module):
    """
    2D Discrete Orthonormal Haar Wavelet Transform (DWT) Downsampler.
    Decomposes input tensor [B, C, H, W] into 4 orthonormal subbands [B, 4*C, H/2, W/2]:
    1. LL: Low-frequency approximation
    2. LH: Horizontal high-frequency edge details
    3. HL: Vertical high-frequency edge details
    4. HH: Diagonal corner high-frequency details
    
    Hadamard-Haar Orthonormality property: H^T * H = I_4 guarantees zero information loss.
    """
    def __init__(self, in_channels: int = 3, out_channels: Optional[int] = None):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # 4 Orthonormal 2x2 Haar kernels (norm = 1)
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)

        # Shape: [4, 1, 2, 2] -> repeat for each input channel: [4*C, 1, 2, 2]
        base_kernels = torch.stack([ll, lh, hl, hh], dim=0) # [4, 2, 2]
        base_kernels = base_kernels.unsqueeze(1)            # [4, 1, 2, 2]
        haar_weights = base_kernels.repeat(in_channels, 1, 1, 1) # [4*C, 1, 2, 2]

        self.register_buffer("haar_weights", haar_weights)

        if out_channels is not None and out_channels != (in_channels * 4):
            self.fusion = nn.Sequential(
                nn.Conv2d(in_channels * 4, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.SiLU(inplace=True)
            )
        else:
            self.fusion = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Grouped stride=2 convolution with orthonormal Haar weights
        # Preserves 100% of spatial energy across LL, LH, HL, HH subbands
        dwt_subbands = F.conv2d(
            x, self.haar_weights.to(dtype=x.dtype), bias=None, stride=2, padding=0, groups=self.in_channels
        )
        if self.fusion is not None:
            return self.fusion(dwt_subbands)
        return dwt_subbands


class STVDifferentialWaveletStem(nn.Module):
    """
    Unified Differential DSP & Wavelet Neural Stem.
    Sequentially processes:
    Input [B, 3, H, W] -> Retinex -> Anisotropic PDE -> Spectral FFT Gate -> Haar DWT -> [B, stem_channels, H/2, W/2]
    """
    def __init__(self, in_channels: int = 3, stem_channels: int = 32):
        super().__init__()
        self.retinex = HomomorphicRetinexLayer(scales=(7, 15, 31))
        self.pde = PeronaMalikPDELayer(num_steps=1, dt=0.15, kappa=0.08)
        self.fft_gate = SpectralFFTGate(channels=in_channels)
        self.wavelet = OrthonormalHaarWaveletDownsample(in_channels=in_channels, out_channels=stem_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Retinex illumination decoupling with residual photometric balance
        x_ret = 0.5 * self.retinex(x) + 0.5 * x
        # 2. Edge-preserving anisotropic shock diffusion
        x_pde = self.pde(x_ret)
        # 3. 2D Spectral FFT frequency gating
        x_fft = self.fft_gate(x_pde)
        # 4. Orthonormal Haar DWT downsampling (H/2, W/2)
        out = self.wavelet(x_fft)
        return out
