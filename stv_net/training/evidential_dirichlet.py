# stv_net/training/evidential_dirichlet.py
"""
SpaceTeknopoliVision (STV) - Evidential Deep Learning & Dirichlet Uncertainty Head
Computes belief masses, epistemic uncertainty u = K / S, and Type-II Maximum Likelihood
Bayes Risk with Kullback-Leibler uniform prior regularization.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidentialDirichletLoss(nn.Module):
    """
    Transforms classification logits into Dirichlet distribution parameters Dir(p | alpha).
    In unknown, Out-of-Distribution (OOD), or negative background regions, drives epistemic
    uncertainty u -> 1.0, eliminating false positive detections.
    """

    def __init__(
        self,
        num_classes: int,
        annealing_epochs: int = 10,
        kl_reg_weight: float = 0.05
    ):
        super().__init__()
        self.num_classes = max(1, int(num_classes))
        self.annealing_epochs = max(1, int(annealing_epochs))
        self.kl_reg_weight = kl_reg_weight

    @staticmethod
    def logits_to_dirichlet(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Converts raw logits [..., K] into:
            evidence: e_k = softplus(z_k) >= 0
            alpha: alpha_k = e_k + 1.0 >= 1.0
            uncertainty: u = K / S in (0, 1]
        """
        clamped_z = torch.clamp(logits, min=-20.0, max=20.0)
        evidence = F.softplus(clamped_z)
        alpha = evidence + 1.0

        K = float(logits.shape[-1])
        strength_S = torch.sum(alpha, dim=-1, keepdim=True)  # [..., 1]
        uncertainty_u = K / strength_S  # u in (0, 1]

        return evidence, alpha, uncertainty_u

    @staticmethod
    def compute_kl_divergence_dirichlet(alpha: torch.Tensor) -> torch.Tensor:
        """
        Analytical computation of D_KL( Dir(p | alpha_tilde) || Dir(p | 1) ).
        Penalizes spurious evidence accumulated on non-target classes, pulling them towards 1.0.
        """
        K = alpha.shape[-1]
        ones = torch.ones_like(alpha)
        sum_alpha = torch.sum(alpha, dim=-1, keepdim=True)

        first_term = (
            torch.lgamma(sum_alpha)
            - torch.lgamma(torch.tensor(float(K), device=alpha.device, dtype=alpha.dtype))
            - torch.sum(torch.lgamma(alpha), dim=-1, keepdim=True)
        )

        second_term = torch.sum(
            (alpha - ones) * (torch.digamma(alpha) - torch.digamma(sum_alpha)),
            dim=-1,
            keepdim=True
        )

        return (first_term + second_term).squeeze(-1)

    def forward(
        self,
        pred_logits: torch.Tensor,    # [B, Q, K]
        target_scores: torch.Tensor,  # [B, Q, K] -> Quality score q for positives, 0 for negatives
        current_epoch: int = 0
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Expected Mean Squared Error Bayes Risk on positive queries +
        non-conflicting background evidence suppression on negative queries +
        Annealed KL Divergence Regularization.
        """
        evidence, alpha, uncertainty = self.logits_to_dirichlet(pred_logits)
        S = torch.sum(alpha, dim=-1, keepdim=True)  # [B, Q, 1]
        expected_p = alpha / S

        pos_mask = (target_scores.max(dim=-1)[0] > 0.0)
        neg_mask = ~pos_mask

        # 1. Expected Squared Error Bayes Risk ONLY on positive matched queries
        #    (Avoids forcing a K-class probability simplex to sum to 1 against an all-zero background target)
        err_term = (target_scores - expected_p) ** 2
        var_term = alpha * (S - alpha) / (S * S * (S + 1.0))
        loss_risk_all = torch.sum(err_term + var_term, dim=-1)  # [B, Q]

        # 2. KL Divergence Regularization for Non-target Classes (positives only)
        y_binary = (target_scores > 0.0).float()
        alpha_tilde = y_binary + (1.0 - y_binary) * alpha
        kl_div = self.compute_kl_divergence_dirichlet(alpha_tilde)

        annealing_coef = min(1.0, float(current_epoch + 1) / float(self.annealing_epochs))
        pos_loss = (loss_risk_all + self.kl_reg_weight * annealing_coef * kl_div)[pos_mask].mean() if pos_mask.any() else (pred_logits.sum() * 0.0)

        # 3. Background queries: gently suppress spurious evidence -> drives u_neg -> 1.0 without fighting VFL
        neg_loss = (evidence[neg_mask] ** 2).mean() if neg_mask.any() else (pred_logits.sum() * 0.0)
        total_edl_loss = pos_loss + 0.1 * neg_loss

        with torch.no_grad():
            u_flat = uncertainty.squeeze(-1)
            mean_u_pos = u_flat[pos_mask].mean().item() if pos_mask.any() else 0.0
            mean_u_neg = u_flat[neg_mask].mean().item() if neg_mask.any() else 1.0

        stats = {
            "edl/loss": float(total_edl_loss.item()),
            "edl/uncertainty_pos": mean_u_pos,
            "edl/uncertainty_neg": mean_u_neg
        }
        return total_edl_loss, stats
