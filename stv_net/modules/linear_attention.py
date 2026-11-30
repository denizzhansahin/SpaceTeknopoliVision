"""
STV-LinearAttention: O(N) Focused Linear Attention with 2D-RoPE Integration.

Section 3.4: Reduces memory and compute complexity from O(N^2) to O(N * d_head),
enabling attention on high-resolution feature maps without memory explosion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from stv_net.modules.rope2d import RotaryEmbedding2D


class FocusedLinearAttention(nn.Module):
    """
    Focused Linear Attention with kernel mapping phi(x) = (ELU(x) + 1)^focus_power
    and O(N) associative factorization: phi(Q) * (phi(K)^T * V).
    """
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        qkv_bias: bool = True,
        focus_power: float = 2.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim % 2 == 0, f"head_dim must be divisible by 2 for 2D-RoPE, got {self.head_dim}"
        self.focus_power = focus_power
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.rope2d = RotaryEmbedding2D(self.head_dim)

    def _kernel(self, x: torch.Tensor) -> torch.Tensor:
        # phi(x) = (ELU(x) + 1)^p
        return (F.elu(x) + 1.0) ** self.focus_power

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """
        x: [B, N, C] where N = H * W
        """
        B, N, C = x.shape
        assert N == h * w, f"Token length {N} != H*W ({h}*{w})"

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2] # [B, heads, N, head_dim]

        # Apply 2D-RoPE
        q, k = self.rope2d(q, k, h, w)

        # Apply non-negative feature map
        q = self._kernel(q * self.scale)
        k = self._kernel(k)

        # O(N) Associative Matrix Multiplication:
        # kv = k^T * v -> [B, heads, head_dim, head_dim]
        kv = torch.einsum("bhnk,bhnv->bhkv", k, v)

        # Normalization factor: z = sum(k, dim=N) -> [B, heads, head_dim]
        # q * z -> [B, heads, N]
        z = k.sum(dim=2, keepdim=True) # [B, heads, 1, head_dim]
        normalizer = torch.einsum("bhnk,bhsk->bhn", q, z) + 1e-6 # [B, heads, N]

        # out = q * kv -> [B, heads, N, head_dim]
        out = torch.einsum("bhnk,bhkv->bhnv", q, kv)
        out = out / normalizer.unsqueeze(-1)

        # Reshape and project
        out = out.permute(0, 2, 1, 3).reshape(B, N, C)
        return self.proj(out)
