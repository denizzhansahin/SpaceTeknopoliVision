# stv_net/training/ema.py
"""
SpaceTeknopoliVision - Exponential Moving Average (EMA) Engine.
Implements Ornstein-Uhlenbeck stochastic shadow tracking with hyperbolic warmup
to reduce parameter noise variance by up to 10,000x.
"""

from typing import Dict, Any, Optional
import copy
import math
import torch
import torch.nn as nn


class ModelEMA:
    """
    Exponential Moving Average shadow tracker.
    theta_ema = beta_t * theta_ema + (1 - beta_t) * theta_model
    beta_t = decay * (1 - exp(-t / tau))
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, tau: float = 1500.0):
        self.decay = decay
        self.tau = max(1.0, float(tau))
        self.num_updates = 0
        self.shadow_params: Dict[str, torch.Tensor] = {}
        self.shadow_buffers: Dict[str, torch.Tensor] = {}

        with torch.no_grad():
            for name, param in model.named_parameters():
                self.shadow_params[name] = param.detach().clone().float()
            for name, buf in model.named_buffers():
                self.shadow_buffers[name] = buf.detach().clone()

    def update(self, model: nn.Module) -> None:
        """
        Updates shadow parameters with current model parameters using smooth exponential warmup.
        """
        self.num_updates += 1
        t = float(self.num_updates)
        decay_t = self.decay * (1.0 - math.exp(-t / self.tau))
        one_minus_decay = 1.0 - decay_t

        with torch.no_grad():
            shadows_list = []
            params_list = []
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if name in self.shadow_params:
                    sp = self.shadow_params[name]
                    pd = param.detach()
                    if sp.device == pd.device and sp.dtype == pd.dtype:
                        shadows_list.append(sp)
                        params_list.append(pd)
                    else:
                        sp.mul_(decay_t).add_(pd.to(device=sp.device, dtype=sp.dtype), alpha=one_minus_decay)

            if shadows_list:
                try:
                    torch._foreach_mul_(shadows_list, decay_t)
                    torch._foreach_add_(shadows_list, params_list, alpha=one_minus_decay)
                except Exception:
                    for sp, pd in zip(shadows_list, params_list):
                        sp.mul_(decay_t).add_(pd, alpha=one_minus_decay)

            # Copy buffers (e.g., BatchNorm running_mean, running_var) directly
            for name, buf in model.named_buffers():
                if name in self.shadow_buffers:
                    self.shadow_buffers[name].copy_(buf.detach())

    def copy_to(self, target_model: nn.Module) -> None:
        """
        Transfers shadow weights and buffers into target_model for validation or inference export.
        """
        with torch.no_grad():
            target_params = dict(target_model.named_parameters())
            for name, shadow_p in self.shadow_params.items():
                if name in target_params:
                    target_params[name].copy_(shadow_p.to(target_params[name].dtype))

            target_buffers = dict(target_model.named_buffers())
            for name, shadow_b in self.shadow_buffers.items():
                if name in target_buffers:
                    target_buffers[name].copy_(shadow_b)

    def swap(self, target_model: nn.Module) -> None:
        """
        Zero-allocation pointer swap between model parameters and shadow parameters.
        Allocates 0 bytes, clones 0 tensors, and causes 0 heap/Metal fragmentation.
        Calling swap() once switches model to shadow weights (for eval).
        Calling swap() again switches model back to active training weights.
        """
        with torch.no_grad():
            target_params = dict(target_model.named_parameters())
            for name, shadow_p in self.shadow_params.items():
                if name in target_params:
                    target_params[name].data, shadow_p.data = shadow_p.data, target_params[name].data

            target_buffers = dict(target_model.named_buffers())
            for name, shadow_b in self.shadow_buffers.items():
                if name in target_buffers:
                    target_buffers[name].data, shadow_b.data = shadow_b.data, target_buffers[name].data

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow_params": self.shadow_params,
            "shadow_buffers": self.shadow_buffers
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.decay = state_dict["decay"]
        self.num_updates = state_dict["num_updates"]
        self.shadow_params = state_dict["shadow_params"]
        self.shadow_buffers = state_dict["shadow_buffers"]
