"""
SpaceTeknopoliVision (STV) - Evidential Deep Learning Uncertainty Head.
Produces positive evidence via Softplus, calculates Dirichlet concentration parameters (alpha),
epistemic uncertainty (u = K / S), and Bayes risk loss with KL divergence regularization.
"""

from typing import Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class STVEvidentialHead(nn.Module):
    """
    Evidential Uncertainty Classification and OOD Rejection Head for STV-Net.
    Converts feature queries into Dirichlet parameters:
        evidence = softplus(linear(x))
        alpha = evidence + 1.0
        S = sum(alpha)
        prob = alpha / S
        uncertainty = K / S
    """
    def __init__(self, in_features: int, num_classes: int, ood_threshold: float = 0.35):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.ood_threshold = ood_threshold

        self.fc = nn.Linear(in_features, num_classes)
        # Bayesian prior bias initialization for low initial evidence (alpha ≈ 1.0, u ≈ 1.0)
        nn.init.constant_(self.fc.bias, -2.0)
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: [B, N, C] or [B, C, H, W] query features
        Returns:
            Dictionary containing:
                'logits': Raw linear projection [..., K]
                'alpha': Dirichlet concentrations [..., K]
                'prob': Expected probability p_k [..., K]
                'uncertainty': Epistemic uncertainty u in [0, 1] [...]
                'variance': Class variances sigma_k^2 [..., K]
                'is_ood': Boolean mask of OOD predictions (u >= ood_threshold)
        """
        if x.dim() == 4:
            x = x.permute(0, 2, 3, 1)  # [B, H, W, C]

        logits = self.fc(x)
        evidence = F.softplus(logits)
        alpha = evidence + 1.0
        S = alpha.sum(dim=-1, keepdim=True).clamp(min=1e-7)

        prob = alpha / S
        uncertainty = (float(self.num_classes) / S.squeeze(-1)).clamp(0.0, 1.0)

        # Class variance: alpha_k * (S - alpha_k) / (S^2 * (S + 1))
        S_denom = S * S * (S + 1.0)
        variance = (alpha * (S - alpha)) / S_denom.clamp(min=1e-7)
        is_ood = uncertainty >= self.ood_threshold

        return {
            "logits": logits,
            "alpha": alpha,
            "prob": prob,
            "uncertainty": uncertainty,
            "variance": variance,
            "is_ood": is_ood
        }


class STVEvidentialLoss(nn.Module):
    """
    Bayes Risk Sum of Squares Loss + KL Divergence against Flat Dirichlet Prior Dir(1).
    """
    def __init__(self, num_classes: int, kl_weight: float = 0.05):
        super().__init__()
        self.num_classes = num_classes
        self.kl_weight = kl_weight

    def forward(self, alpha: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            alpha: [N, K] Dirichlet parameters
            target: [N] class indices or [N, K] one-hot vectors
        """
        if target.dim() == 1:
            target_one_hot = F.one_hot(target, num_classes=self.num_classes).float()
        else:
            target_one_hot = target.float()

        S = alpha.sum(dim=-1, keepdim=True).clamp(min=1e-7)
        prob = alpha / S

        # 1. Bayes Risk Loss: sum((y_k - p_k)^2) + sum(alpha_k * (S - alpha_k) / (S^2 * (S + 1)))
        err = torch.sum((target_one_hot - prob) ** 2, dim=-1)
        var = torch.sum(alpha * (S - alpha) / (S * S * (S + 1.0)).clamp(min=1e-7), dim=-1)
        loss_risk = torch.mean(err + var)

        # 2. KL Regularization towards flat Dirichlet prior
        alpha_tilde = target_one_hot + (1.0 - target_one_hot) * alpha
        S_tilde = alpha_tilde.sum(dim=-1, keepdim=True).clamp(min=1e-7)

        first_term = (
            torch.lgamma(S_tilde.squeeze(-1))
            - torch.lgamma(torch.tensor(float(self.num_classes), device=alpha.device))
            - torch.sum(torch.lgamma(alpha_tilde), dim=-1)
        )
        second_term = torch.sum(
            (alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(S_tilde)),
            dim=-1
        )
        loss_kl = torch.mean(first_term + second_term)

        return loss_risk + self.kl_weight * loss_kl
