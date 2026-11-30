# stv_net/training/lora.py
"""
SpaceTeknopoliVision - Low-Rank Adaptation (LoRA) Engine.
Enables fine-tuning with intrinsic rank r << min(d_in, d_out)
and zero-latency inference merge (W_final = W_0 + (alpha / r) * B @ A).
"""

from typing import List, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    LoRA wrapper around an nn.Linear layer.
    h = W_0 x + b_0 + (alpha / r) * (B @ A @ x)
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0
    ):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.is_merged = False

        # 1. Base weights: frozen
        self.weight = nn.Parameter(base_linear.weight.detach().clone(), requires_grad=False)
        if base_linear.bias is not None:
            self.bias = nn.Parameter(base_linear.bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter('bias', None)

        # 2. Trainable LoRA low-rank projections:
        # A: [rank, in_features] initialized with Kaiming Uniform
        # B: [out_features, rank] initialized to 0
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_merged:
            return F.linear(x, self.weight, self.bias)

        base_out = F.linear(x, self.weight, self.bias)
        # x: [..., in_features] -> (x @ A^T): [..., rank] -> ((x @ A^T) @ B^T): [..., out_features]
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    def merge(self) -> None:
        """Folds LoRA low-rank delta into base weight: W_0 <- W_0 + (alpha / r) * (B @ A)"""
        if self.is_merged:
            return
        with torch.no_grad():
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.add_(delta_w)
            self.is_merged = True

    def unmerge(self) -> None:
        """Unfolds LoRA delta to resume fine-tuning: W_0 <- W_0 - (alpha / r) * (B @ A)"""
        if not self.is_merged:
            return
        with torch.no_grad():
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.sub_(delta_w)
            self.is_merged = False


class LoRAInjector:
    """
    Injects and manages LoRA adapters throughout an STV-Net model.
    """

    @staticmethod
    def inject_lora(
        model: nn.Module,
        target_substrings: Optional[List[str]] = None,
        rank: int = 8,
        alpha: float = 16.0
    ) -> int:
        """
        Replaces target nn.Linear layers matching target_substrings with LoRALinear.
        Returns total number of replaced layers.
        """
        if target_substrings is None:
            # By default inject into linear attention projections, transformer QKV, and FFN
            target_substrings = [
                "q_proj", "k_proj", "v_proj", "out_proj",
                "in_proj", "qkv_proj", "ffn.fc1", "ffn.fc2",
                "linear1", "linear2"
            ]

        injected_count = 0

        def _replace_module(parent: nn.Module, child_name: str, child_mod: nn.Module, full_name: str):
            nonlocal injected_count
            if isinstance(child_mod, nn.Linear):
                if any(sub in full_name for sub in target_substrings):
                    lora_layer = LoRALinear(child_mod, rank=rank, alpha=alpha)
                    setattr(parent, child_name, lora_layer)
                    injected_count += 1
            else:
                for sub_name, sub_mod in list(child_mod.named_children()):
                    _replace_module(child_mod, sub_name, sub_mod, f"{full_name}.{sub_name}")

        for name, mod in list(model.named_children()):
            _replace_module(model, name, mod, name)

        return injected_count

    @staticmethod
    def merge_and_unload(model: nn.Module) -> None:
        """
        Merges LoRA weights and replaces LoRALinear layers back with standard nn.Linear layers.
        Ensures zero-latency deployment without any LoRA dependencies.
        """
        def _unload_module(parent: nn.Module, child_name: str, child_mod: nn.Module):
            if isinstance(child_mod, LoRALinear):
                child_mod.merge()
                linear = nn.Linear(
                    child_mod.in_features,
                    child_mod.out_features,
                    bias=(child_mod.bias is not None),
                    device=child_mod.weight.device,
                    dtype=child_mod.weight.dtype
                )
                with torch.no_grad():
                    linear.weight.copy_(child_mod.weight)
                    if child_mod.bias is not None:
                        linear.bias.copy_(child_mod.bias)
                setattr(parent, child_name, linear)
            else:
                for sub_name, sub_mod in list(child_mod.named_children()):
                    _unload_module(child_mod, sub_name, sub_mod)

        for name, mod in list(model.named_children()):
            _unload_module(model, name, mod)
