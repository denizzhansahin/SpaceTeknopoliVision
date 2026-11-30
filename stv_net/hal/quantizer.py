# stv_net/hal/quantizer.py
"""
SpaceTeknopoliVision - Python INT8 Post-Training Quantizer (PTQ) & KL-Divergence Calibration.
"""

from typing import NamedTuple, Tuple
import math
import torch
import torch.nn as nn


class QuantizationParams(NamedTuple):
    scale: float
    zero_point: int
    threshold: float


class PyTorchINT8Quantizer:
    """
    Symmetric INT8 Quantizer with MinMax and KL-Divergence calibration.
    """

    @staticmethod
    def calibrate_minmax(tensor: torch.Tensor) -> QuantizationParams:
        max_val = float(tensor.detach().abs().max())
        threshold = max(max_val, 1e-7)
        scale = threshold / 127.0
        return QuantizationParams(scale=scale, zero_point=0, threshold=threshold)

    @staticmethod
    def calibrate_kl_divergence(
        tensor: torch.Tensor,
        num_bins: int = 2048,
        num_quant_bins: int = 128
    ) -> QuantizationParams:
        with torch.no_grad():
            flat = tensor.detach().abs().flatten().float()
            max_val = float(flat.max())
            if max_val < 1e-7:
                return QuantizationParams(scale=1e-7 / 127.0, zero_point=0, threshold=1e-7)

            # Compute histogram of absolute values
            hist = torch.histc(flat, bins=num_bins, min=0.0, max=max_val)
            bin_width = max_val / float(num_bins)

            min_kl = float("inf")
            best_T = num_bins - 1

            start_T = max(num_quant_bins + 1, int(num_bins * 0.7))
            for T in range(start_T, num_bins):
                # P distribution
                P = hist[:T].clone()
                P[-1] += hist[T:].sum()

                # Quantize P into num_quant_bins and expand back to Q
                bins_per_quant = T / float(num_quant_bins)
                Q = torch.zeros_like(P)

                for q in range(num_quant_bins):
                    start = int(q * bins_per_quant)
                    end = min(T, int((q + 1) * bins_per_quant))
                    if start >= end:
                        continue

                    sub_P = P[start:end]
                    mask = (sub_P > 0)
                    cnt = mask.sum()
                    if cnt > 0:
                        val = sub_P.sum() / float(cnt)
                        Q[start:end] = torch.where(mask, val, torch.zeros_like(sub_P))

                sum_P = P.sum()
                sum_Q = Q.sum()
                if sum_P < 1e-9 or sum_Q < 1e-9:
                    continue

                P_prob = P / sum_P
                Q_prob = Q / sum_Q

                # KL divergence: sum(P * log(P / Q))
                mask = (P_prob > 0)
                kl = (P_prob[mask] * torch.log((P_prob[mask] + 1e-9) / (Q_prob[mask] + 1e-9))).sum().item()

                if kl < min_kl:
                    min_kl = kl
                    best_T = T

            threshold = (float(best_T) + 0.5) * bin_width
            scale = threshold / 127.0
            return QuantizationParams(scale=scale, zero_point=0, threshold=threshold)

    @staticmethod
    def quantize(tensor: torch.Tensor, scale: float) -> torch.Tensor:
        inv_scale = 1.0 / max(scale, 1e-9)
        q = torch.clamp(torch.round(tensor * inv_scale), -128.0, 127.0).to(torch.int8)
        return q

    @staticmethod
    def dequantize(q_tensor: torch.Tensor, scale: float) -> torch.Tensor:
        return q_tensor.float() * scale
