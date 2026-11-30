"""SpaceTeknopoliVision - Teacher-Student Exponential Moving Average Framework (Phase Y6).

Manages student and teacher model pairs with momentum parameter updating.
Conforms to Plan 18 Section 4.3.
"""

from __future__ import annotations

import copy
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn


class TeacherStudentEMA(nn.Module):
    """Manages student-teacher model pairs with exponential moving average weight updates."""

    def __init__(
        self,
        student_model: nn.Module,
        teacher_model: Optional[nn.Module] = None,
        base_momentum: float = 0.996,
        final_momentum: float = 1.0,
    ):
        super().__init__()
        self.student = student_model
        self.base_momentum = float(base_momentum)
        self.final_momentum = float(final_momentum)

        if teacher_model is not None:
            self.teacher = teacher_model
        else:
            self.teacher = copy.deepcopy(student_model)

        # Freeze teacher weights: no gradient propagation to teacher
        for p in self.teacher.parameters():
            p.requires_grad = False

    def get_momentum(self, current_step: int, total_steps: int) -> float:
        """Computes cosine momentum schedule increasing from base_momentum to final_momentum."""
        if total_steps <= 0:
            return self.base_momentum
        progress = min(1.0, max(0.0, current_step / float(total_steps)))
        # Cosine ramp: momentum = final - (final - base) * (cos(pi * progress) + 1) / 2
        cos_val = (math.cos(math.pi * progress) + 1.0) / 2.0
        return self.final_momentum - (self.final_momentum - self.base_momentum) * cos_val

    @torch.no_grad()
    def update_teacher(self, current_step: int = 0, total_steps: int = 1000) -> float:
        """Updates teacher parameters: theta_t <- lambda * theta_t + (1 - lambda) * theta_s."""
        m = self.get_momentum(current_step, total_steps)

        for p_s, p_t in zip(self.student.parameters(), self.teacher.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=(1.0 - m))

        for b_s, b_t in zip(self.student.buffers(), self.teacher.buffers()):
            # Copy non-parameter buffers directly
            b_t.copy_(b_s)

        return m

    def forward(self, student_inputs: torch.Tensor, teacher_inputs: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs forward passes through both student and teacher models."""
        student_out = self.student(student_inputs)
        with torch.no_grad():
            t_inp = teacher_inputs if teacher_inputs is not None else student_inputs
            teacher_out = self.teacher(t_inp)
        return student_out, teacher_out
