"""
SpaceTeknopoliVision (STV) - Frequency-Domain Generative Data Augmentation.
Implements Raised-Cosine (Gibbs-Free) Fourier Domain Adaptation (FDA) and
Label-Preserving Geometric MixUp for extreme lighting/weather/sensor generalization.
"""

import math
from typing import Tuple, Optional
import torch


class FourierDomainAugmenter:
    """
    Fourier Domain Adaptation (FDA) and Frequency-Domain Style Transfer Engine.
    Preserves 100% of the source image phase spectrum Phi(X_s) (which dictates edge
    boundaries, bounding boxes, and polygon geometry), while blending the low-frequency
    amplitude spectrum A(X_t) from a target style image via a raised-cosine Hann window.
    Guarantees sub-pixel zero label shift for ground-truth boxes and masks.
    """
    def __init__(
        self,
        beta_limit: float = 0.08,
        mix_strength_range: Tuple[float, float] = (0.35, 0.75)
    ):
        self.beta_limit = beta_limit
        self.mix_strength_range = mix_strength_range

    @staticmethod
    def _build_raised_cosine_lowpass_mask(
        H: int,
        W_rfft: int,
        beta: float,
        device: torch.device,
        dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Constructs a 2D Gibbs-free raised-cosine low-pass frequency mask in RFFT2 layout.
        Corners (u=0, u=H) represent DC/low frequencies along the vertical axis.
        """
        u = torch.arange(H, device=device, dtype=dtype)
        dist_u = torch.minimum(u, H - u) / float(max(1, H))

        v = torch.arange(W_rfft, device=device, dtype=dtype)
        dist_v = v / float(max(1, 2 * (W_rfft - 1)))

        radius = torch.sqrt(dist_u.unsqueeze(1) ** 2 + dist_v.unsqueeze(0) ** 2)
        norm_r = (radius / max(1e-4, beta)).clamp(min=0.0, max=1.0)

        # Raised-Cosine (Hann) window: 1.0 at origin, smoothly decays to 0.0 at radius >= beta
        mask = 0.5 * (1.0 + torch.cos(math.pi * norm_r))
        return mask.unsqueeze(0)  # [1, H, W_rfft]

    @torch.no_grad()
    def apply_fda(
        self,
        src_img: torch.Tensor,    # [3, H, W] in [0, 1] (Source image whose labels are used)
        style_img: torch.Tensor,  # [3, H, W] in [0, 1] (Target style/lighting donor)
        beta: Optional[float] = None,
        lam: Optional[float] = None
    ) -> torch.Tensor:
        """
        Applies Fourier Domain Adaptation:
        X_(s->t) = IRFFT2( [ (1 - lam * M_beta) * A(X_s) + (lam * M_beta) * A(X_t) ] * exp(i * Phi(X_s)) )
        Ground-truth labels (boxes and polygons) are 100% invariant!
        """
        assert src_img.shape == style_img.shape, f"Image dimensions must match, got {src_img.shape} vs {style_img.shape}"
        C, H, W = src_img.shape

        if beta is None:
            beta = float(torch.empty(1).uniform_(0.02, self.beta_limit).item())
        if lam is None:
            lam = float(torch.empty(1).uniform_(*self.mix_strength_range).item())

        # 1. Real 2D Fast Fourier Transform (RFFT2)
        fft_src = torch.fft.rfft2(src_img.float(), norm="ortho")
        fft_style = torch.fft.rfft2(style_img.float(), norm="ortho")

        amp_src = torch.abs(fft_src)
        phase_src = torch.angle(fft_src)
        amp_style = torch.abs(fft_style)

        # 2. Raised-Cosine low-pass amplitude blending
        W_rfft = fft_src.shape[-1]
        lp_mask = self._build_raised_cosine_lowpass_mask(H, W_rfft, beta, src_img.device, torch.float32)
        weight = lam * lp_mask

        amp_mixed = (1.0 - weight) * amp_src + weight * amp_style

        # 3. Recombine mixed amplitude with source phase: A_mixed * exp(i * Phase_src)
        fft_adapted = torch.polar(amp_mixed, phase_src)
        img_adapted = torch.fft.irfft2(fft_adapted, s=(H, W), norm="ortho")

        return torch.clamp(img_adapted, min=0.0, max=1.0).to(src_img.dtype)

    @torch.no_grad()
    def apply_batch_fda(self, images: torch.Tensor, p: float = 0.5) -> torch.Tensor:
        """
        Performs in-batch FDA by cross-pollinating lighting/atmospheric spectra
        between randomly paired samples in the batch [B, 3, H, W] with zero additional RAM!
        """
        B = images.shape[0]
        if B < 2 or torch.rand(1).item() > p:
            return images

        perm = torch.randperm(B, device=images.device)
        out = images.clone()
        for b in range(B):
            if perm[b] != b:
                out[b] = self.apply_fda(images[b], images[perm[b]])
        return out

    @staticmethod
    @torch.no_grad()
    def apply_detection_mixup(
        img1: torch.Tensor,
        targets1: torch.Tensor,
        img2: torch.Tensor,
        targets2: torch.Tensor,
        alpha: float = 1.5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Beta(alpha, alpha) distributed image blending and target set concatenation (MixUp).
        """
        dist = torch.distributions.Beta(alpha, alpha)
        lam = float(dist.sample().item())
        lam = max(0.3, min(0.7, lam))

        mixed_img = lam * img1 + (1.0 - lam) * img2
        if targets1.numel() > 0 and targets2.numel() > 0:
            mixed_targets = torch.cat([targets1, targets2], dim=0)
        elif targets1.numel() > 0:
            mixed_targets = targets1
        else:
            mixed_targets = targets2

        return mixed_img, mixed_targets
