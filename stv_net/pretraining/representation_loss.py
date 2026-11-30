"""SpaceTeknopoliVision - Representation Learning and Distillation Losses (Phase Y6).

Provides Knowledge Distillation (KL divergence), intermediate feature alignment,
and composite self-supervised training loss suites.
Conforms to Plan 18 Section 4.3.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class KnowledgeDistillationLoss(nn.Module):
    """Kullback-Leibler divergence knowledge distillation loss with temperature scaling."""

    def __init__(self, temperature: float = 4.0, reduction: str = "batchmean"):
        super().__init__()
        self.temperature = max(1e-4, float(temperature))
        self.reduction = reduction

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        """Computes L_KD = T^2 * KL(softmax(z_t / T) || log_softmax(z_s / T))."""
        T = self.temperature
        log_p_s = F.log_softmax(student_logits / T, dim=-1)
        p_t = F.softmax(teacher_logits / T, dim=-1)

        kl = F.kl_div(log_p_s, p_t, reduction=self.reduction)
        return (T * T) * kl


class FeatureDistillationLoss(nn.Module):
    """Intermediate stage feature alignment loss with optional linear adapter."""

    def __init__(
        self,
        student_dim: int,
        teacher_dim: int,
        loss_type: str = "mse",  # 'mse' or 'cosine'
    ):
        super().__init__()
        self.student_dim = student_dim
        self.teacher_dim = teacher_dim
        self.loss_type = loss_type

        if student_dim != teacher_dim:
            self.adapter: Optional[nn.Module] = nn.Linear(student_dim, teacher_dim)
        else:
            self.adapter = None

    def forward(self, student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
        """Projects student feature and computes alignment loss with teacher feature."""
        s = self.adapter(student_feat) if self.adapter is not None else student_feat

        if self.loss_type == "cosine":
            s_norm = F.normalize(s, p=2, dim=-1)
            t_norm = F.normalize(teacher_feat, p=2, dim=-1)
            return (1.0 - (s_norm * t_norm).sum(dim=-1)).mean()
        else:
            return F.mse_loss(s, teacher_feat)


class CompositeSelfSupervisedLoss(nn.Module):
    """Combines masked reconstruction loss, student-teacher cross-entropy, and feature alignment."""

    def __init__(
        self,
        weight_reconstruction: float = 1.0,
        weight_kd: float = 1.0,
        weight_feature: float = 0.5,
    ):
        super().__init__()
        self.w_rec = weight_reconstruction
        self.w_kd = weight_kd
        self.w_feat = weight_feature

    def forward(
        self,
        reconstruction_loss: Optional[torch.Tensor] = None,
        kd_loss: Optional[torch.Tensor] = None,
        feature_loss: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Aggregates active loss terms into total loss."""
        total = torch.tensor(0.0, device=(reconstruction_loss.device if reconstruction_loss is not None else None))

        metrics = {}
        if reconstruction_loss is not None:
            total = total + self.w_rec * reconstruction_loss
            metrics["reconstruction_loss"] = reconstruction_loss.detach()
        if kd_loss is not None:
            total = total + self.w_kd * kd_loss
            metrics["kd_loss"] = kd_loss.detach()
        if feature_loss is not None:
            total = total + self.w_feat * feature_loss
            metrics["feature_loss"] = feature_loss.detach()

        metrics["total_loss"] = total
        return metrics
