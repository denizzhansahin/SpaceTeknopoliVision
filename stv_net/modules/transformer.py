"""
STV-Transformer Modules: Pre-RMSNorm, SwiGLU FFN, DropPath, and Stage Blocks.

Section 3.4: Deep context transformers and linear former stage blocks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from stv_net.modules.linear_attention import FocusedLinearAttention


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (Pre-RMSNorm).
    Formula: RMSNorm(x) = (x / sqrt(mean(x^2) + eps)) * weight
    Eliminates mean subtraction overhead.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C] or [B, C, H, W]
        var = torch.mean(x ** 2, dim=-1, keepdim=True)
        norm_x = x * torch.rsqrt(var + self.eps)
        return norm_x * self.weight


class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network:
    Formula: SwiGLU(x) = (SiLU(x * W1) * (x * W2)) * W3
    """
    def __init__(self, dim: int, hidden_dim: Optional[int] = None, expansion: float = 2.667):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(dim * expansion)
            # Ensure hidden_dim is divisible by 8 for hardware acceleration
            hidden_dim = ((hidden_dim + 7) // 8) * 8

        self.w1 = nn.Linear(dim, hidden_dim, bias=False) # Gate
        self.w2 = nn.Linear(dim, hidden_dim, bias=False) # Value
        self.w3 = nn.Linear(hidden_dim, dim, bias=False) # Output projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample.
    Preserves expectation: E[eta / (1 - p) * F(x)] = F(x).
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_() # Binarize
        output = x.div(keep_prob) * random_tensor
        return output


class STVLinearFormerBlock(nn.Module):
    """
    Stage 3 Block at 1/16 scale:
    Pre-RMSNorm + FocusedLinearAttention + Pre-RMSNorm + SwiGLU.
    """
    def __init__(self, dim: int, num_heads: int = 4, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = FocusedLinearAttention(dim, num_heads=num_heads)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        # x is [B, N, C]
        x = x + self.drop_path1(self.attn(self.norm1(x), h, w))
        x = x + self.drop_path2(self.ffn(self.norm2(x)))
        return x


def build_2d_sincos_pos_embed(
    h: int,
    w: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    temperature: float = 10000.0,
) -> torch.Tensor:
    """Generates 2D sinusoidal positional embedding [1, H*W, dim] (RT-DETR AIFI style)."""
    grid_y = torch.arange(h, device=device, dtype=torch.float32)
    grid_x = torch.arange(w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    pos_dim = dim // 4
    if pos_dim == 0:
        return torch.zeros((1, h * w, dim), device=device, dtype=dtype)
    omega = torch.arange(pos_dim, device=device, dtype=torch.float32) / float(pos_dim)
    omega = 1.0 / (temperature ** omega)

    out_x = gx.reshape(-1, 1) * omega.unsqueeze(0)
    out_y = gy.reshape(-1, 1) * omega.unsqueeze(0)
    pe = torch.cat([out_x.sin(), out_x.cos(), out_y.sin(), out_y.cos()], dim=-1)
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    return pe.unsqueeze(0).to(dtype=dtype)


class STVGlobalTransformerBlock(nn.Module):
    """
    Stage 4 Block at 1/32 scale:
    Standard Multi-Head Self-Attention with Pre-RMSNorm, 2D Sinusoidal PE, SwiGLU, and DropPath.
    """
    def __init__(self, dim: int, num_heads: int = 8, drop_path: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.norm1 = RMSNorm(dim)
        self.mha = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, pos_embed: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x is [B, N, C]
        norm_x = self.norm1(x)
        q = k = (norm_x + pos_embed) if pos_embed is not None else norm_x
        attn_out, _ = self.mha(q, k, norm_x, need_weights=False)
        x = x + self.drop_path1(attn_out)
        x = x + self.drop_path2(self.ffn(self.norm2(x)))
        return x
