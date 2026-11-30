"""
STV-2D-RoPE: Resolution-Independent 2D Rotary Position Embeddings.

Enables processing horizontal (1920x1080), vertical (1080x1920), square (640x640),
or 4K canvas sizes without requiring positional interpolation or grid resizing.
"""

import torch
import torch.nn as nn
from typing import Tuple


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dimensions of the input (preserving odd leftovers)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half: 2 * half]
    rem = x[..., 2 * half:]
    return torch.cat((-x2, x1, rem), dim=-1)


class RotaryEmbedding2D(nn.Module):
    """
    2D Rotary Position Embedding (2D-RoPE).
    Splits the head dimension into two equal halves:
    - First half encodes X-axis spatial coordinates
    - Second half encodes Y-axis spatial coordinates
    Supports arbitrary head dimensions (both even and odd half-dimensions).
    """
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.dim_half_x = dim // 2
        self.dim_half_y = dim - self.dim_half_x
        self.dim_half = self.dim_half_x  # Backward compatibility

        # Number of frequency pairs for X and Y components
        self.n_freq_x = self.dim_half_x // 2
        self.n_freq_y = self.dim_half_y // 2

        self.pad_x_size = self.dim_half_x - 2 * self.n_freq_x
        self.pad_y_size = self.dim_half_y - 2 * self.n_freq_y

        # Frequencies for X and Y components
        inv_freq_x = 1.0 / (base ** (torch.arange(0, self.n_freq_x * 2, 2).float() / max(self.n_freq_x * 2, 1)))
        inv_freq_y = 1.0 / (base ** (torch.arange(0, self.n_freq_y * 2, 2).float() / max(self.n_freq_y * 2, 1)))

        self.register_buffer("inv_freq_x", inv_freq_x, persistent=False)
        self.register_buffer("inv_freq_y", inv_freq_y, persistent=False)
        self.register_buffer("inv_freq", inv_freq_x, persistent=False)
        self._cos_sin_cache = {}

    def _compute_cos_sin(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_key = (h, w, device, dtype)
        cached = self._cos_sin_cache.get(cache_key)
        if cached is not None:
            return cached

        # Generate coordinate meshes
        grid_y = torch.arange(h, device=device, dtype=self.inv_freq_y.dtype)
        grid_x = torch.arange(w, device=device, dtype=self.inv_freq_x.dtype)

        # Outer product: [W, n_freq_x] and [H, n_freq_y]
        freqs_x = torch.einsum("i,j->ij", grid_x, self.inv_freq_x)
        freqs_y = torch.einsum("i,j->ij", grid_y, self.inv_freq_y)

        # Repeat frequencies across pairs: [W, 2 * n_freq_x] and [H, 2 * n_freq_y]
        freqs_x = torch.cat((freqs_x, freqs_x), dim=-1)
        if self.pad_x_size > 0:
            pad_x = torch.zeros((w, self.pad_x_size), device=device, dtype=freqs_x.dtype)
            freqs_x = torch.cat((freqs_x, pad_x), dim=-1)

        freqs_y = torch.cat((freqs_y, freqs_y), dim=-1)
        if self.pad_y_size > 0:
            pad_y = torch.zeros((h, self.pad_y_size), device=device, dtype=freqs_y.dtype)
            freqs_y = torch.cat((freqs_y, pad_y), dim=-1)

        # Repeat frequencies across coordinates:
        # freqs_x: [W, dim_half_x] -> expand to [H, W, dim_half_x]
        # freqs_y: [H, dim_half_y] -> expand to [H, W, dim_half_y]
        freqs_x = freqs_x.unsqueeze(0).expand(h, w, -1)
        freqs_y = freqs_y.unsqueeze(1).expand(h, w, -1)

        # Combined 2D frequencies: [H, W, dim] -> flatten to [H*W, dim]
        freqs = torch.cat((freqs_x, freqs_y), dim=-1).reshape(h * w, self.dim)

        cos = freqs.cos().to(dtype)
        sin = freqs.sin().to(dtype)
        if len(self._cos_sin_cache) > 8:
            self._cos_sin_cache.clear()
        self._cos_sin_cache[cache_key] = (cos, sin)
        return cos, sin

    def forward(self, q: torch.Tensor, k: torch.Tensor, h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Applies 2D-RoPE to Query and Key tensors.
        q, k shape: [B, num_heads, N, head_dim], where N = H * W.
        """
        cos, sin = self._compute_cos_sin(h, w, q.device, q.dtype)
        # Reshape cos, sin to [1, 1, N, head_dim]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        # Apply RoPE independently to X (first half) and Y (second half)
        cos_x = cos[..., :self.dim_half_x]
        cos_y = cos[..., self.dim_half_x:]
        sin_x = sin[..., :self.dim_half_x]
        sin_y = sin[..., self.dim_half_x:]

        q_x, q_y = q[..., :self.dim_half_x], q[..., self.dim_half_x:]
        k_x, k_y = k[..., :self.dim_half_x], k[..., self.dim_half_x:]

        q_x_rot = (q_x * cos_x) + (_rotate_half(q_x) * sin_x)
        q_y_rot = (q_y * cos_y) + (_rotate_half(q_y) * sin_y)
        q_rot = torch.cat((q_x_rot, q_y_rot), dim=-1)

        k_x_rot = (k_x * cos_x) + (_rotate_half(k_x) * sin_x)
        k_y_rot = (k_y * cos_y) + (_rotate_half(k_y) * sin_y)
        k_rot = torch.cat((k_x_rot, k_y_rot), dim=-1)

        return q_rot, k_rot
