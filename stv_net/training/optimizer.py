# stv_net/training/optimizer.py
"""
SpaceTeknopoliVision - Optimizer & Learning Rate Schedule Engine.
Implements:
1. Fisher Information Matrix-principled Layer-wise LR Decay (xi = 0.75)
2. Decoupled Weight Decay (AdamW) with 1D parameter exemptions (biases, norms, fusion weights)
3. Linear Warmup + Cosine Annealing LR Scheduler
"""

from typing import List, Dict, Any, Tuple
import math
import torch
import torch.nn as nn
from torch.optim import AdamW


def get_layer_depth_index(param_name: str) -> int:
    """
    Returns depth level (0..5) for layer-wise learning rate decay:
    0: AnisoStem (Earliest feature filters, largest Fisher curvature)
    1: ConvStage
    2: LinearFormer
    3: GlobalTransformer
    4: BiFPN Neck
    5: DeformDecoder & DualHeads (Task-specific head)
    """
    if "stem" in param_name or "aniso_stem" in param_name:
        return 0
    elif "stage2" in param_name or "conv_stage" in param_name or "down_2_to_3" in param_name:
        return 1
    elif "stage3" in param_name or "linear_former" in param_name or "down_3_to_4" in param_name:
        return 2
    elif "stage4" in param_name or "global_transformer" in param_name or "down_4_to_5" in param_name:
        return 3
    elif "neck" in param_name or "bifpn" in param_name:
        return 4
    else:
        return 5


def build_stv_optimizer(
    model: nn.Module,
    base_lr: float = 2e-4,
    min_lr: float = 1e-6,
    weight_decay: float = 1e-4,
    layer_decay_xi: float = 0.75,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    optimizer_type: str = "adamw",
    precond_update_freq: int = 20,
) -> torch.optim.Optimizer:
    """
    Builds optimizer with layer-wise LR decay and decoupled 1D no-decay rules.
    Supports optimizer_type='adamw' and optimizer_type='shampoo' (Second-Order Kronecker Shampoo).
    """
    param_groups: Dict[Tuple[int, bool], List[torch.Tensor]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        depth = get_layer_depth_index(name)

        # 1D tensors (biases, normalization weights/biases, BiFPN fusion weights)
        is_no_decay = (
            param.dim() <= 1
            or "bias" in name
            or "norm" in name
            or "fusion_weights" in name
        )

        key = (depth, is_no_decay)
        if key not in param_groups:
            param_groups[key] = []
        param_groups[key].append(param)

    # Construct PyTorch optimizer param groups
    optimizer_groups: List[Dict[str, Any]] = []
    for (depth, is_no_decay), params in param_groups.items():
        lr_scale = layer_decay_xi ** (5 - depth)
        group_lr = max(min_lr, base_lr * lr_scale)
        group_wd = 0.0 if is_no_decay else weight_decay

        optimizer_groups.append({
            "params": params,
            "lr": group_lr,
            "weight_decay": group_wd,
            "betas": betas,
            "eps": eps,
            "depth": depth,
            "initial_lr": group_lr
        })

    if optimizer_type.lower() == "shampoo":
        from stv_net.training.kronecker_opt import STVKroneckerShampoo
        return STVKroneckerShampoo(
            optimizer_groups,
            lr=base_lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            precond_update_freq=precond_update_freq,
        )

    return AdamW(optimizer_groups, lr=base_lr, weight_decay=weight_decay, betas=betas, eps=eps)


class CosineWarmupScheduler:
    """
    Per-iteration Linear Warmup + Cosine Annealing Learning Rate Scheduler.
    """

    def __init__(
        self,
        optimizer: AdamW,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 1e-6
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = max(total_steps, warmup_steps + 1)
        self.min_lr = min_lr
        self.current_step = 0
        self.plateau_scale = 1.0
        self.resume_warmup_start_step = 0
        self.resume_warmup_steps = 0
        self.resume_start_lrs: List[float] = []

        # Store base lr for each param group
        for group in self.optimizer.param_groups:
            if "initial_lr" not in group:
                group["initial_lr"] = group["lr"]

    def configure_resume_warmup(self, start_step: int, warmup_steps: int, start_lrs: List[float]) -> None:
        """Configure a smooth linear warmup window starting at `start_step` on resume."""
        self.resume_warmup_start_step = max(0, int(start_step))
        self.resume_warmup_steps = max(0, int(warmup_steps))
        self.resume_start_lrs = list(start_lrs)

    def reduce_on_plateau(self, factor: float = 0.5) -> Tuple[float, float]:
        """
        Multiplicatively scales down the post-warmup cosine LR on validation plateau
        while respecting `min_lr`. Returns `(old_max_lr, new_max_lr)`.
        """
        old_lr = max(self.get_last_lr()) if self.optimizer.param_groups else 0.0
        if old_lr <= self.min_lr * 1.05:
            return old_lr, old_lr
        self.plateau_scale = max(1e-4, self.plateau_scale * float(factor))
        self._apply_lr()
        new_lr = max(self.get_last_lr()) if self.optimizer.param_groups else 0.0
        return old_lr, new_lr

    def _cosine_lr(self, base: float, step: int) -> float:
        w = self.warmup_steps
        T = self.total_steps
        if step < w and w > 0:
            alpha = float(step) / float(w)
            return self.min_lr + (base - self.min_lr) * alpha
        decay_steps = max(1, T - w)
        progress = min(max(float(step - w) / float(decay_steps), 0.0), 1.0)
        cos_lr = self.min_lr + 0.5 * (base - self.min_lr) * (1.0 + math.cos(math.pi * progress))
        return max(self.min_lr, cos_lr * self.plateau_scale)

    def step(self) -> None:
        self.current_step += 1
        self._apply_lr()

    def set_step(self, step: int) -> None:
        self.current_step = max(0, int(step))
        self._apply_lr()

    def _apply_lr(self) -> None:
        t = self.current_step
        rw_start = self.resume_warmup_start_step
        rw_steps = self.resume_warmup_steps

        for idx, group in enumerate(self.optimizer.param_groups):
            base = group["initial_lr"]
            if rw_steps > 0 and rw_start <= t < rw_start + rw_steps:
                # Smooth linear ramp from previous checkpoint LR to target cosine LR at end of warmup
                target_lr = self._cosine_lr(base, rw_start + rw_steps)
                start_lr = self.resume_start_lrs[idx] if idx < len(self.resume_start_lrs) else self.min_lr
                alpha = float(t - rw_start) / float(rw_steps)
                lr = start_lr + (target_lr - start_lr) * alpha
            else:
                lr = self._cosine_lr(base, t)

            group["lr"] = lr

    def get_last_lr(self) -> List[float]:
        return [group["lr"] for group in self.optimizer.param_groups]
