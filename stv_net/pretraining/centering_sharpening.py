"""SpaceTeknopoliVision - Centering & Sharpening for Self-Distillation (Phase Y6).

Prevents dimensional collapse in self-distillation via dynamic center tracking
and asymmetric teacher/student temperature sharpening.
Conforms to Plan 18 Section 4.3.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CenteringSharpening(nn.Module):
    """Tracks dynamic center state and applies temperature sharpening to teacher outputs."""

    def __init__(
        self,
        output_dim: int,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.teacher_temp = max(1e-4, float(teacher_temp))
        self.student_temp = max(1e-4, float(student_temp))
        self.center_momentum = float(center_momentum)

        # Register non-parameter persistent buffer for center state
        self.register_buffer("center", torch.zeros(1, output_dim))

    @torch.no_grad()
    def update_center(self, teacher_output: torch.Tensor) -> None:
        """Updates center vector using current batch mean: c <- m*c + (1-m)*mean."""
        batch_mean = teacher_output.mean(dim=0, keepdim=True)
        self.center = self.center * self.center_momentum + batch_mean * (1.0 - self.center_momentum)

    def teacher_probabilities(self, teacher_logits: torch.Tensor) -> torch.Tensor:
        """Centers and sharpens teacher output: p_t = softmax((z_t - c) / tau_t)."""
        centered = teacher_logits - self.center
        return F.softmax(centered / self.teacher_temp, dim=-1)

    def student_probabilities(self, student_logits: torch.Tensor) -> torch.Tensor:
        """Computes student distribution with student temperature: p_s = softmax(z_s / tau_s)."""
        return F.softmax(student_logits / self.student_temp, dim=-1)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        update_center: bool = True,
    ) -> torch.Tensor:
        """Computes cross-entropy distillation loss between student and sharpened teacher."""
        with torch.no_grad():
            if update_center and self.training:
                self.update_center(teacher_logits)
            p_t = self.teacher_probabilities(teacher_logits)

        # Student log-softmax
        log_p_s = F.log_softmax(student_logits / self.student_temp, dim=-1)

        # Cross-entropy: - sum(p_t * log_p_s)
        loss = -torch.sum(p_t * log_p_s, dim=-1).mean()
        return loss
