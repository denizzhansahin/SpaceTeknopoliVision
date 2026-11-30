# stv_net/training/weight_surgery.py
"""
SpaceTeknopoliVision - Spectral Weight Surgery & Transfer Learning Engine.
Implements:
1. Eckart-Young-Mirsky SVD Subspace Projection for Class Morphing (Cold -> Cnew)
2. Bayesian Prior Probability Bias Initialization (pi_0 = 0.01 -> b_0 = -4.595)
3. Progressive Unfreezing Schedule (Head Warmup -> Neck/Decoder -> Full Network)
4. BatchNorm Statistics Evaluation Locking
"""

from typing import Dict, Any, NamedTuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SurgeryReport(NamedTuple):
    exact_matched_tensors: int
    svd_morphed_tensors: int
    interpolated_tensors: int
    newly_initialized: int


def compute_prior_bias(prior_prob: float = 0.01) -> float:
    """
    Computes prior logit bias for foreground probability pi_0:
    b_0 = -ln((1 - pi_0) / pi_0)
    For pi_0 = 0.01, b_0 ~= -4.59511985
    """
    prior_prob = min(max(prior_prob, 1e-5), 1.0 - 1e-5)
    return -math.log((1.0 - prior_prob) / prior_prob)


def svd_morph_linear_weight(w_old: torch.Tensor, c_new: int) -> torch.Tensor:
    """
    Morphs classification weight matrix W_old [C_old, D] into W_new [C_new, D]
    using Eckart-Young-Mirsky SVD subspace projection and RMS energy conservation.
    """
    with torch.no_grad():
        c_old, d_dim = w_old.shape
        w_fp32 = w_old.to(torch.float32)

        # W_old = U * diag(S) * Vh
        U, S, Vh = torch.linalg.svd(w_fp32, full_matrices=True)
        rank = S.shape[0]

        # Calculate RMS energy per row of the reference model
        old_row_rms = float(w_fp32.norm() / math.sqrt(c_old))

        if c_new <= rank:
            # Case A: Class reduction or specialization (C_new <= rank)
            Vh_sub = Vh[:c_new]                  # [c_new, D]
            S_sub  = S[:c_new].unsqueeze(1)      # [c_new, 1]

            # Generate random orthogonal rotation Q_orth [c_new, c_new]
            rand_mat = torch.randn(c_new, c_new, device=w_old.device, dtype=torch.float32)
            Q_orth, R_mat = torch.linalg.qr(rand_mat)
            diag_sign = torch.sign(torch.diagonal(R_mat, 0)).unsqueeze(0)
            Q_orth = Q_orth * diag_sign

            w_new = torch.matmul(Q_orth, S_sub * Vh_sub)
        else:
            # Case B: Class expansion (C_new > rank)
            base_part = S.unsqueeze(1) * Vh[:rank]  # [rank, D]
            extra_rows = c_new - rank
            median_s = float(S.median())
            extra_part = torch.randn(extra_rows, d_dim, device=w_old.device, dtype=torch.float32) * (
                median_s / math.sqrt(d_dim)
            )
            w_new = torch.cat([base_part, extra_part], dim=0)

        # Rescale so new matrix has identical row RMS energy as reference
        new_row_rms = float(w_new.norm() / math.sqrt(c_new))
        if new_row_rms > 1e-8:
            w_new.mul_(old_row_rms / new_row_rms)

        return w_new.to(w_old.dtype)


class WeightSurgeon:
    """
    Handles model weight surgery, transfer learning from reference checkpoints,
    and progressive unfreezing schedules.
    """

    @classmethod
    def morph_weights(
        cls,
        target_model: nn.Module,
        ref_state_dict: Dict[str, torch.Tensor],
        prior_prob: float = 0.01
    ) -> SurgeryReport:
        """Alias for perform_spectral_weight_surgery."""
        return cls.perform_spectral_weight_surgery(target_model, ref_state_dict, prior_prob)

    @staticmethod
    def perform_spectral_weight_surgery(
        target_model: nn.Module,
        ref_state_dict: Dict[str, torch.Tensor],
        prior_prob: float = 0.01
    ) -> SurgeryReport:
        """
        Transfers weights from reference model to target model with SVD surgery on class heads.
        """
        exact_matched = 0
        svd_morphed = 0
        interpolated = 0
        newly_init = 0

        prior_bias_val = compute_prior_bias(prior_prob)
        target_params = dict(target_model.named_parameters())
        target_buffers = dict(target_model.named_buffers())

        with torch.no_grad():
            for name, param in target_params.items():
                if name not in ref_state_dict:
                    newly_init += 1
                    continue

                ref_t = ref_state_dict[name].to(param.device)

                # Case 1: Exact shape match (Backbone, BiFPN, Transformer, Decoder)
                if param.shape == ref_t.shape:
                    param.copy_(ref_t.to(param.dtype))
                    exact_matched += 1

                # Case 2: 2D linear weight mismatch in class heads [C_new, D] vs [C_old, D]
                elif param.dim() == 2 and ref_t.dim() == 2 and param.shape[1] == ref_t.shape[1]:
                    morphed = svd_morph_linear_weight(ref_t, param.shape[0])
                    param.copy_(morphed.to(param.dtype))
                    svd_morphed += 1

                # Case 3: 1D bias vector of class head
                elif param.dim() == 1 and ref_t.dim() == 1 and "cls_head" in name:
                    param.fill_(prior_bias_val)
                    svd_morphed += 1

                # Case 4: 4D Conv kernel spatial size mismatch
                elif param.dim() == 4 and ref_t.dim() == 4 and param.shape[:2] == ref_t.shape[:2]:
                    resized = F.interpolate(
                        ref_t.unsqueeze(0).to(torch.float32),
                        size=param.shape[2:],
                        mode='bilinear',
                        align_corners=True
                    ).squeeze(0)
                    param.copy_(resized.to(param.dtype))
                    interpolated += 1

                else:
                    newly_init += 1

            # Transfer buffers (e.g., BatchNorm running_mean, running_var)
            for name, buf in target_buffers.items():
                if name in ref_state_dict and buf.shape == ref_state_dict[name].shape:
                    buf.copy_(ref_state_dict[name].to(buf.device, buf.dtype))

        return SurgeryReport(
            exact_matched_tensors=exact_matched,
            svd_morphed_tensors=svd_morphed,
            interpolated_tensors=interpolated,
            newly_initialized=newly_init
        )

    @staticmethod
    def apply_progressive_unfreezing(
        model: nn.Module,
        current_epoch: int,
        warmup_head_epochs: int = 5,
        warmup_neck_epochs: int = 15
    ) -> None:
        """
        Progressive unfreezing:
        - current_epoch < warmup_head: Only dual_heads trainable
        - warmup_head <= current_epoch < warmup_neck: Heads + BiFPN + Decoder trainable
        - current_epoch >= warmup_neck: Full model trainable
        Also locks BatchNorm running statistics to eval() mode when frozen.
        """
        for name, param in model.named_parameters():
            is_head = ("heads" in name or "dual_heads" in name)
            is_neck_or_dec = ("neck" in name or "bifpn" in name or "decoder" in name or "query_selector" in name)

            if current_epoch < warmup_head_epochs:
                param.requires_grad = is_head
            elif current_epoch < warmup_neck_epochs:
                param.requires_grad = (is_head or is_neck_or_dec)
            else:
                param.requires_grad = True

        # Lock BatchNorm running stats when frozen
        if current_epoch < warmup_neck_epochs:
            for module in model.modules():
                if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    if hasattr(module, "weight") and module.weight is not None:
                        if not module.weight.requires_grad:
                            module.eval()
